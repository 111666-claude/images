// Copyright (c) 2026, the go-images authors
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

package ops

import (
	"errors"
	"fmt"
	"image"
	"math"

	"github.com/go-images/images/internal/kernels"
)

// Focus stacking for images of the same size that have already been aligned.
//
// A camera focuses one distance at a time: in a macro photograph the near
// texture and the far object are sharp in different exposures, and each is
// blurred in the other. Averaging the exposures blurs both, because every
// pixel becomes the mean of a sharp and a soft sample. Focus stacking keeps,
// at each place in the picture, the exposure that carries detail there.
//
// # Method
//
// Sharpness is a LOCAL HIGH-FREQUENCY ENERGY: the mean of the squared 3×3
// discrete Laplacian over a square window. A flat region has an energy of
// zero; a black/white stripe edge produces a large Laplacian and therefore a
// large energy. For source i the selection weight is
//
//	w_i = (e_i + ε)^Power,  ε = 1e-12 (an energy floor, see focusEpsilon)
//
// and the output is the weighted mean of the sources' premultiplied RGBA
// samples. Equal energies give equal weights, so a tie — two identically sharp
// sources, or two flat ones — is an ordinary mean of the inputs rather than an
// arbitrary choice among them. ε is a floor: without it a region with no high
// frequencies at all would have zero weight in every source, and the normalised
// mean would be 0/0. With it, flat regions fall back to an equal-weight mean.
//
// ⛔ THE WEIGHTS ARE SMOOTH BECAUSE THE ENERGY IS A WINDOW MEAN, not because
// the weights are filtered afterwards. The Laplacian is squared and averaged
// over a (2·Radius+1)² window, so it changes continuously as a sharp region
// approaches; the weight, a continuous function of that mean, changes with it.
// Fusion is per-pixel, never per-tile: there is no block boundary to leave a
// seam. A small band of blending remains within one window of a focus
// boundary, which is the point — a hard switch at that boundary reads as a
// line even when both sides are sharp.
//
// # Alpha
//
// image.RGBA stores premultiplied samples, so the weighted mean of the four
// channels is itself a valid premultiplied sample: RGB is the mean of each
// source's colour weighted by its coverage, A the mean of the coverages. A
// pixel fully transparent in a source has nothing there, so that source does
// not vote at that pixel: its alpha-0 premultiplied colour carries no
// information, and counting it would dilute the coverage of the only source
// that does have content. Where every source is transparent, the result is
// transparent. Sharpness is measured on the luminance composited over white,
// so transparency reads as paper rather than as a black edge.
//
// # Alignment and memory
//
// Registration is NOT done here. The caller must already have aligned the
// frames — for a tripod focus stack that is the camera; for hand-held frames
// it is a separate alignment step. Images whose dimensions differ are refused
// rather than resampled, because resampling would be registration by another
// name. Non-zero Bounds are accepted; their Dx and Dy must agree.
//
// One energy plane and one source's samples are live at a time, and their
// scratch is allocated once and reused whatever the stack depth. The
// accumulators are four float64 per pixel plus the weight sum, so memory grows
// with the image, not with the number of images: a hundred-frame stack does
// not need a hundred images' worth of memory.

// FocusOptions tunes FocusStack. The zero value is usable and means the
// defaults named on each field.
type FocusOptions struct {
	// Radius is the half-width of the square window over which the local
	// high-frequency energy is measured. Zero means 4, a 9×9 window: large
	// enough to look past one sensitive pixel, small enough to follow a change
	// of focus across a frame. A larger radius makes the source weights change
	// more gradually across a focus boundary and a smaller one follows finer
	// detail. This is the smoothing control, not a tile size.
	Radius int

	// Power is the exponent applied to the local energy when it becomes a
	// selection weight. Zero means 2. Larger values prefer the sharpest source
	// more strongly and blend less in the neighbourhood of a boundary; smaller
	// values blend more. It must be above 0 and at most 8.
	Power float64
}

func (o FocusOptions) withDefaults() FocusOptions {
	if o.Radius == 0 {
		o.Radius = 4
	}
	if o.Power == 0 {
		o.Power = 2
	}
	return o
}

// maxFocusRadius bounds the half-width of the window at 1024 pixels. The
// window mean is computed with a running sum, so nothing is allocated in
// proportion to the radius; the bound exists because x+radius+1 must not
// overflow int on a 32-bit target, and because a window wider than any image
// this library decodes by default (40 megapixels has a side below 8192) is
// already the whole picture, so a wider one measures nothing new.
const maxFocusRadius = 1024

// maxFocusPower bounds the exponent. The largest squared Laplacian of an 8-bit
// luminance is (4·255)² = 1 040 400; at Power 8 the largest weight is about
// 1.1×10⁴⁸, still a finite float64, so normalising cannot produce inf/inf.
const maxFocusPower = 8

// focusEpsilon is the energy floor described above: one grey level squared.
// Written as 1e-12 rather than 1 on purpose. A striped picture's energy is in
// the thousands and a blurred copy of it in the hundreds, so an epsilon of 1
// would lift the blurred source's weight by a factor of (1+1/1)² — fine for a
// strong boundary, but for a nearly flat pair it would swamp the difference
// the weights are meant to express. The floor only has to keep 0/0 from
// happening; it does not need to be perceptible.
const focusEpsilon = 1e-12

// Errors returned by FocusStack.
var (
	// ErrFocusEmpty reports an empty stack: there is no picture to make.
	ErrFocusEmpty = errors.New("ops: focus stack has no images")

	// ErrFocusImage reports a nil or empty image in the stack.
	ErrFocusImage = errors.New("ops: focus stack contains a nil or empty image")

	// ErrFocusSize reports images whose dimensions differ. Alignment is the
	// caller's job, so this is not repaired here: scaling one frame to another
	// would invent an alignment and change what is being compared.
	ErrFocusSize = errors.New("ops: focus stack images differ in size")

	// ErrFocusOptions reports a FocusOptions that cannot be honoured.
	ErrFocusOptions = errors.New("ops: invalid focus options")
)

func (o FocusOptions) validate() error {
	switch {
	case o.Radius < 0:
		return fmt.Errorf("%w: Radius is %d, and must not be negative", ErrFocusOptions, o.Radius)
	case o.Radius > maxFocusRadius:
		return fmt.Errorf("%w: Radius is %d, and must be at most %d", ErrFocusOptions, o.Radius, maxFocusRadius)
	case !(o.Power > 0): // NaN fails this comparison too
		return fmt.Errorf("%w: Power is %g, and must be above 0", ErrFocusOptions, o.Power)
	case o.Power > maxFocusPower:
		return fmt.Errorf("%w: Power is %g, and must be at most %d", ErrFocusOptions, o.Power, maxFocusPower)
	}
	return nil
}

// FocusStack combines a stack of aligned images into one picture that is sharp
// everywhere: at each pixel the sources are weighted by their local
// high-frequency energy, so the exposure that carries detail there is
// preferred, with a smooth transition across focus boundaries rather than a
// visible seam.
//
// The images must all have the same Dx and Dy; their rectangle origins may
// differ, since ToRGBA anchors each at the origin. Registration is not
// performed: the caller must supply frames that are already aligned. A single
// image is copied through byte for byte, alpha included. For several images
// the result is a weighted mean of premultiplied samples, so a source fully
// transparent at a pixel does not vote there, and a pixel transparent in every
// source stays transparent.
//
// It returns ErrFocusSize when the dimensions disagree, ErrFocusEmpty for an
// empty stack, ErrFocusImage for a nil or empty frame and ErrFocusOptions for
// options outside their bounds. The inputs are never modified.
func FocusStack(imgs []image.Image, opt FocusOptions) (*image.RGBA, error) {
	if len(imgs) == 0 {
		return nil, fmt.Errorf("%w: the stack is empty", ErrFocusEmpty)
	}
	opt = opt.withDefaults()
	if err := opt.validate(); err != nil {
		return nil, err
	}

	for i, img := range imgs {
		if img == nil {
			return nil, fmt.Errorf("%w: image %d is nil", ErrFocusImage, i)
		}
	}
	b := imgs[0].Bounds()
	w, h := b.Dx(), b.Dy()
	if w <= 0 || h <= 0 {
		return nil, fmt.Errorf("%w: image 0 is %dx%d", ErrFocusImage, w, h)
	}
	for i, img := range imgs[1:] {
		ib := img.Bounds()
		if ib.Dx() != w || ib.Dy() != h {
			return nil, fmt.Errorf("%w: image %d is %dx%d, image 0 is %dx%d",
				ErrFocusSize, i+1, ib.Dx(), ib.Dy(), w, h)
		}
	}

	// One image is not a stack. Copying it out explicitly keeps single-image
	// use byte-for-byte faithful — including any alpha — rather than sending
	// the pixels through a weighted mean whose rounding only needs to agree.
	if len(imgs) == 1 {
		return cloneRGBA(ToRGBA(imgs[0])), nil
	}

	n := w * h
	// The accumulators: premultiplied RGBA times the selection weight, and the
	// sum of those weights, per pixel. Both are accumulated across sources, so
	// their size is independent of the stack depth.
	acc := make([]float64, n*4)
	den := make([]float64, n)
	scratch := newFocusScratch(n)

	for _, img := range imgs {
		src := ToRGBA(img)
		energy := scratch.energy(src, w, h, opt.Radius)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				i := y*w + x
				// ToRGBA's result is origin-anchored even when the caller's
				// image was not, so address it by its own coordinates rather
				// than through the stack's (possibly non-zero) origin.
				di := src.PixOffset(x, y)
				a := src.Pix[di+3]
				// Transparent means "nothing here", not "black here": do not
				// let an absent source dilute the coverage of one that has
				// content, and leave its zero-weight pixel at zero.
				if a == 0 {
					continue
				}
				wgt := math.Pow(energy[i]+focusEpsilon, opt.Power)
				den[i] += wgt
				ai := i * 4
				acc[ai] += wgt * float64(src.Pix[di])
				acc[ai+1] += wgt * float64(src.Pix[di+1])
				acc[ai+2] += wgt * float64(src.Pix[di+2])
				acc[ai+3] += wgt * float64(a)
			}
		}
	}

	dst := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			i := y*w + x
			d := den[i]
			if d == 0 {
				// Transparent in every source: the zero RGBA left in place is
				// transparent black, which is the right answer.
				continue
			}
			di := dst.PixOffset(x, y)
			ai := i * 4
			alpha := kernels.ClampByte(acc[ai+3] / d)
			r := kernels.ClampByte(acc[ai] / d)
			g := kernels.ClampByte(acc[ai+1] / d)
			bl := kernels.ClampByte(acc[ai+2] / d)
			// Weighted means of valid premultiplied samples stay valid
			// (r ≤ a), but the four channels are rounded independently, and an
			// input that arrived through AsRGBA may be straight-alpha bytes
			// (r > a) to begin with. Clamping keeps the result a valid
			// premultiplied pixel under both conventions.
			if r > alpha {
				r = alpha
			}
			if g > alpha {
				g = alpha
			}
			if bl > alpha {
				bl = alpha
			}
			dst.Pix[di] = r
			dst.Pix[di+1] = g
			dst.Pix[di+2] = bl
			dst.Pix[di+3] = alpha
		}
	}
	return dst, nil
}

// cloneRGBA returns a fresh, origin-anchored copy of img. It is used for the
// one-image case, where ToRGBA may have handed back the caller's own pixels.
func cloneRGBA(img *image.RGBA) *image.RGBA {
	b := img.Bounds()
	dst := image.NewRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	for y := 0; y < b.Dy(); y++ {
		so := img.PixOffset(b.Min.X, b.Min.Y+y)
		do := y * 4 * b.Dx()
		copy(dst.Pix[do:do+4*b.Dx()], img.Pix[so:so+4*b.Dx()])
	}
	return dst
}

// A focusScratch holds the working planes for one source's energy, allocated
// once for the whole stack so the number of allocations does not grow with the
// depth.
type focusScratch struct {
	lum, lap, tmp, plane []float64
}

func newFocusScratch(n int) *focusScratch {
	return &focusScratch{
		lum:   make([]float64, n),
		lap:   make([]float64, n),
		tmp:   make([]float64, n),
		plane: make([]float64, n),
	}
}

// energy returns the local high-frequency energy of src: the mean of the
// squared 3×3 discrete Laplacian over a (2·radius+1)² window, one float64 per
// pixel. The returned slice is scratch-owned and valid until the next call.
func (s *focusScratch) energy(src *image.RGBA, w, h, radius int) []float64 {
	b := src.Bounds()
	for y := 0; y < h; y++ {
		row := src.Pix[src.PixOffset(b.Min.X, b.Min.Y+y) : src.PixOffset(b.Min.X, b.Min.Y+y)+4*w]
		for x := 0; x < w; x++ {
			i := 4 * x
			inv := uint16(255 - row[i+3])
			// Rec. 601 luminance of the pixel composited over white, saturating
			// at 255: transparent reads as paper, and AsRGBA's straight-alpha
			// (255,255,255,0) does not wrap to 254.
			r := float64(satAdd(row[i], inv))
			g := float64(satAdd(row[i+1], inv))
			bl := float64(satAdd(row[i+2], inv))
			s.lum[y*w+x] = 0.299*r + 0.587*g + 0.114*bl
		}
	}

	// The squared Laplacian, with clamp-to-edge addressing: the same border
	// convention as the rest of this package's filters.
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			i := y*w + x
			c := s.lum[i]
			l := s.lum[y*w+clampFocus(x-1, w)]
			r := s.lum[y*w+clampFocus(x+1, w)]
			u := s.lum[clampFocus(y-1, h)*w+x]
			d := s.lum[clampFocus(y+1, h)*w+x]
			v := 4*c - l - r - u - d
			s.lap[i] = v * v
		}
	}
	focusBoxMean(s.plane, s.lap, s.tmp, w, h, radius)
	return s.plane
}

// clampFocus is clamp-to-edge addressing over [0,n).
func clampFocus(i, n int) int {
	if i < 0 {
		return 0
	}
	if i >= n {
		return n - 1
	}
	return i
}

// focusBoxMean writes into dst the mean of src over the (2·radius+1)² window
// centred on each pixel, with clamp-to-edge addressing, using tmp as the
// intermediate plane. It is separable and uses a running sum, so the cost is
// O(width·height) whatever the radius.
func focusBoxMean(dst, src, tmp []float64, w, h, radius int) {
	if radius <= 0 {
		copy(dst, src)
		return
	}
	win := float64(2*radius + 1)

	for y := 0; y < h; y++ {
		row := y * w
		var sum float64
		// A clamped window still slides by exactly one sample: the multiset of
		// clamped positions for x+1 differs from that for x only in the sample
		// entering at the right and the one leaving at the left, even when both
		// clamp to the border.
		for dx := -radius; dx <= radius; dx++ {
			sum += src[row+clampFocus(dx, w)]
		}
		for x := 0; x < w; x++ {
			tmp[row+x] = sum / win
			sum += src[row+clampFocus(x+radius+1, w)] - src[row+clampFocus(x-radius, w)]
		}
	}

	for x := 0; x < w; x++ {
		var sum float64
		for dy := -radius; dy <= radius; dy++ {
			sum += tmp[clampFocus(dy, h)*w+x]
		}
		for y := 0; y < h; y++ {
			dst[y*w+x] = sum / win
			sum += tmp[clampFocus(y+radius+1, h)*w+x] - tmp[clampFocus(y-radius, h)*w+x]
		}
	}
}
