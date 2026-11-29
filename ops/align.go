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
)

// Bounded integer translation registration.
//
// Two frames of a burst shot a moment apart rarely land on the same pixel
// grid: the second is a few pixels right or down of the first. Subtracting one
// from the other then marks every edge twice — once where it is and once
// where it moved — which reads as "everything changed". The cure is to measure
// the integer shift first and subtract only after moving the frames back into
// register.
//
// # Method
//
// An exhaustive search over the integer window ±maxShift on both axes, scoring
// every candidate by the ZERO-MEAN NORMALISED CROSS-CORRELATION (ZNCC,
// Pearson's r) of the pixels that overlap under it, computed on Rec. 601
// luminance.
//
// ⛔ ZNCC, NOT A SUM OF SQUARED DIFFERENCES, and the difference is the task.
// ZNCC subtracts the mean and divides by the standard deviation OF THE
// OVERLAP, so adding a constant to one frame — or scaling it by a positive
// gain — changes no candidate's score and therefore cannot move the answer.
// An SSD would instead prefer whichever shift lines the brighter frame up
// with itself, and a cross-correlation without the mean subtraction would do
// the same. It also compares frames of different overall exposure on equal
// terms, which is what a burst does when auto-exposure moves a notch between
// shots.
//
// # Bounds
//
// The search is the displacement window and nothing else: candidates are
// limited to ±maxShift on each axis (further clamped to the largest shift that
// can still overlap at all), so the work is O((2·MaxShift+1)² · w·h) in the
// worst case and no caller can ask for an unbounded search. Candidates that
// leave too little overlap to score are skipped rather than scored on a
// handful of pixels; if none is left, [ErrAlignOverlap] says so. Images are
// compared in their own coordinates, so a non-zero Bounds.Min is irrelevant to
// the displacement, and nothing is written through to either input.

// DefaultAlignMinOverlap is the fraction of the image that must overlap for a
// candidate shift to be scored when [AlignOptions.MinOverlap] is zero.
const DefaultAlignMinOverlap = 0.25

// alignMinPairs is the absolute floor on the number of overlapping pixel
// pairs, whatever MinOverlap works out to. One pixel cannot have a variance
// and two describe only a line; four is the smallest patch that has a
// two-dimensional neighbourhood.
const alignMinPairs = 4

// Errors returned by the alignment functions.
var (
	// ErrAlignEmpty reports an image with no pixels (including a nil image
	// argument).
	ErrAlignEmpty = errors.New("ops: an image to align has no pixels")

	// ErrAlignIncompatible reports images of different dimensions. Only an
	// integer translation is searched, so the frames must be the same size.
	ErrAlignIncompatible = errors.New("ops: the images to align have different dimensions")

	// ErrAlignOverlap reports that no shift in the search leaves enough
	// overlap to score: MinOverlap excludes every candidate, or so few pixels
	// survive the transparent-pixel exclusion that there is nothing to
	// correlate.
	ErrAlignOverlap = errors.New("ops: no shift in the search has enough overlap")

	// ErrAlignConstant reports that there is no intensity variation to align:
	// an input is a flat colour, or no candidate shift brings the varying
	// parts of both frames into the same overlap. A constant displacement
	// cannot be told apart from any other, so none is reported.
	ErrAlignConstant = errors.New("ops: there is no intensity variation to align")

	// ErrAlignOptions reports a search that cannot be carried out as
	// described: a negative maxShift, or a MinOverlap outside (0, 1].
	ErrAlignOptions = errors.New("ops: the alignment search cannot be carried out as described")
)

// AlignOptions tunes the translation search. The zero value is usable and
// means the defaults named on each field.
type AlignOptions struct {
	// MinOverlap is the least fraction of the image's pixels that must
	// overlap under a candidate shift for that shift to be scored. Zero means
	// [DefaultAlignMinOverlap] (0.25).
	//
	// ⛔ IT IS A GUARD ON WHAT A SCORE MEANS, not a tunable. A shift that
	// leaves a sliver of overlap can reach a high correlation by fitting a
	// handful of pixels — a few dozen samples are enough to make a noise peak
	// look like a match — and the score no longer describes the scene. Below
	// this fraction the candidate is skipped outright, which is why the
	// result can be the zero shift on frames that plainly moved: the shift
	// that explains them was never admissible. Raise it to demand near-total
	// overlap; lower it to allow large shifts on small frames. The default
	// already admits a two-pixel shift on a 5×5 frame, where the overlap is
	// 3×4 of 25 pixels (0.48).
	//
	// The fraction is taken of the pixels that can participate — the image
	// area, or, with ExcludeTransparent, the smaller of the two frames' opaque
	// counts — so a cut-out is not judged against a canvas it never fills.
	// There is also an absolute floor of four overlapping pixel pairs, below
	// which ZNCC cannot describe anything two-dimensional.
	MinOverlap float64

	// ExcludeTransparent drops every pixel pair in which the reference or the
	// moving pixel has alpha 0. Zero already means "fully transparent" here,
	// so a frame whose unused border was produced by [Warp] (transparent
	// corners, or the strip left by an earlier shift) is compared only where
	// it actually holds data. Without this, a transparent pixel contributes
	// its stored colour — usually (0,0,0) — and those black margins vote on
	// every candidate. Partial alpha is not excluded: a half-covering pixel
	// still carries the scene.
	ExcludeTransparent bool
}

func (o AlignOptions) withDefaults() AlignOptions {
	if o.MinOverlap == 0 {
		o.MinOverlap = DefaultAlignMinOverlap
	}
	return o
}

// validate refuses a search that cannot be carried out, rather than carrying
// out a different one. Every comparison is written so that NaN fails it.
func (o AlignOptions) validate(maxShift int) error {
	if maxShift < 0 {
		return fmt.Errorf("%w: maxShift is %d, and must not be negative", ErrAlignOptions, maxShift)
	}
	if !(o.MinOverlap > 0) || o.MinOverlap > 1 {
		return fmt.Errorf("%w: MinOverlap is %g, and must be above 0 and at most 1", ErrAlignOptions, o.MinOverlap)
	}
	return nil
}

// TranslationOffset measures the integer translation that brings moving onto
// ref, without producing the aligned image. It returns (dx, dy) such that
// moving(x-dx, y-dy) matches ref(x, y) in the overlap, i.e. the displacement
// the moving frame's content must undergo to land on the reference. A frame
// made by moving the reference right 2 and down 1 therefore measures (-2, -1);
// applying it moves that frame left 2 and up 1, back into register.
//
// The search is bounded to |dx| ≤ maxShift and |dy| ≤ maxShift (and in any
// case to the largest shift that still leaves an overlap), and every candidate
// is scored by the zero-mean normalised cross-correlation of the overlapping
// Rec. 601 luminance, so a global brightness change between the frames does
// not change the result. Shifts leaving less than [AlignOptions.MinOverlap]
// of the frame (and fewer than four pairs) are not scored.
//
// Equal scores are resolved deterministically: the shift nearer the origin
// wins, then the smaller |dx|, then the smaller dx, then the smaller dy.
//
// It returns [ErrAlignEmpty] for a nil or zero-area image,
// [ErrAlignIncompatible] when the dimensions differ, [ErrAlignOverlap] when no
// shift leaves enough overlap, [ErrAlignConstant] when there is no intensity
// variation to align, and [ErrAlignOptions] for a search that cannot be
// carried out. Neither image is modified.
func TranslationOffset(ref, moving image.Image, maxShift int, opt AlignOptions) (image.Point, error) {
	if ref == nil || moving == nil {
		return image.Point{}, fmt.Errorf("%w: nil image", ErrAlignEmpty)
	}
	rb, mb := ref.Bounds(), moving.Bounds()
	if rb.Dx() <= 0 || rb.Dy() <= 0 || mb.Dx() <= 0 || mb.Dy() <= 0 {
		return image.Point{}, fmt.Errorf("%w: reference %v, moving %v", ErrAlignEmpty, rb, mb)
	}
	if rb.Dx() != mb.Dx() || rb.Dy() != mb.Dy() {
		return image.Point{}, fmt.Errorf("%w: reference %dx%d, moving %dx%d",
			ErrAlignIncompatible, rb.Dx(), rb.Dy(), mb.Dx(), mb.Dy())
	}
	opt = opt.withDefaults()
	if err := opt.validate(maxShift); err != nil {
		return image.Point{}, err
	}
	w, h := rb.Dx(), rb.Dy()

	lumA, alphaA := alignLuma(ref)
	lumB, alphaB := alignLuma(moving)
	// Constancy is decided on the whole frame before the search, and on the
	// pixels that participate in it. A flat frame makes every candidate's
	// variance zero, so the search would run over every shift to end in
	// "undefined" for all of them; deciding first both saves that and names
	// the input that cannot be registered. With transparent exclusion the
	// ignored margin must not count as variation, hence the mask.
	na, loA, hiA := alignRange(lumA, alphaA, opt.ExcludeTransparent)
	nb, loB, hiB := alignRange(lumB, alphaB, opt.ExcludeTransparent)
	switch {
	case na == 0:
		return image.Point{}, fmt.Errorf("%w: the reference image has no opaque pixels", ErrAlignOverlap)
	case nb == 0:
		return image.Point{}, fmt.Errorf("%w: the moving image has no opaque pixels", ErrAlignOverlap)
	case loA == hiA:
		return image.Point{}, fmt.Errorf("%w: the reference image is a constant colour", ErrAlignConstant)
	case loB == hiB:
		return image.Point{}, fmt.Errorf("%w: the moving image is a constant colour", ErrAlignConstant)
	}

	// need is the minimum number of pairs a candidate must contribute, a
	// fraction of the smaller frame's PARTICIPATING pixels: with transparent
	// exclusion the usable area is smaller than the canvas, and measuring the
	// floor against pixels that cannot join any pair would refuse a perfectly
	// good pair of cut-outs. Without exclusion the two counts are the image
	// area. int64: a hand-built image far larger than anything allocatable is
	// rejected by the allocation long before this product, but the multiply
	// should not wrap on the way there.
	var usable int64
	if opt.ExcludeTransparent {
		usable = int64(min(na, nb))
	} else {
		usable = int64(w) * int64(h)
	}
	need := int(math.Ceil(opt.MinOverlap * float64(usable)))
	if need < alignMinPairs {
		need = alignMinPairs
	}

	// The window is clamped to the largest shift that can overlap at all.
	// maxShift arrives from a caller and may be int-max; enumerating it
	// directly would overflow the loop bounds and, for a merely large value,
	// spend the day on candidates whose overlap is empty. W-1 is the largest
	// dx with a single column in common, H-1 the same for dy. This also makes
	// the work bounded by the image size as well as by the caller's range.
	mx := min(maxShift, w-1)
	my := min(maxShift, h-1)

	best := image.Point{}
	bestScore := 0.0
	haveBest := false
	eligible := false // some candidate had enough overlap
	scored := false   // some candidate had variation in both overlaps
	for ty := -my; ty <= my; ty++ {
		for tx := -mx; tx <= mx; tx++ {
			// The reference side of the overlap: ref pixel (x,y) pairs with
			// moving pixel (x-tx, y-ty), so ref only enters where that moving
			// coordinate exists.
			loX, hiX := max(0, tx), min(w, w+tx)
			loY, hiY := max(0, ty), min(h, h+ty)
			rw := hiX - loX
			if rw*(hiY-loY) < alignMinPairs {
				continue
			}
			var sumA, sumB, sumAA, sumBB, sumAB float64
			pairs := 0
			if opt.ExcludeTransparent {
				for y := loY; y < hiY; y++ {
					ai, bi := y*w+loX, (y-ty)*w+loX-tx
					for x := 0; x < rw; x++ {
						if alphaA[ai+x] == 0 || alphaB[bi+x] == 0 {
							continue
						}
						av, bv := lumA[ai+x], lumB[bi+x]
						sumA += av
						sumB += bv
						sumAA += av * av
						sumBB += bv * bv
						sumAB += av * bv
						pairs++
					}
				}
			} else {
				for y := loY; y < hiY; y++ {
					ai, bi := y*w+loX, (y-ty)*w+loX-tx
					for x := 0; x < rw; x++ {
						av, bv := lumA[ai+x], lumB[bi+x]
						sumA += av
						sumB += bv
						sumAA += av * av
						sumBB += bv * bv
						sumAB += av * bv
						pairs++
					}
				}
			}
			if pairs >= need {
				eligible = true
			}
			if pairs < need {
				continue
			}
			nf := float64(pairs)
			// Σ(v-m)² without a second pass: Σv² - n·m². The relative floors
			// keep a mathematically constant overlap (Σv² - Σv·Σv/n rounds to
			// a few ulps, not to zero) from passing as variation; a real
			// intensity difference of one byte level is far above them.
			va := sumAA - sumA*sumA/nf
			vb := sumBB - sumB*sumB/nf
			if va <= 1e-12*sumAA || vb <= 1e-12*sumBB {
				continue
			}
			score := (sumAB - sumA*sumB/nf) / math.Sqrt(va*vb)
			scored = true
			if !haveBest || score > bestScore ||
				(score == bestScore && alignNearer(image.Pt(tx, ty), best)) {
				best, bestScore, haveBest = image.Pt(tx, ty), score, true
			}
		}
	}
	if !eligible {
		return image.Point{}, fmt.Errorf("%w: no shift within %d pixels leaves %d pixel pairs",
			ErrAlignOverlap, maxShift, need)
	}
	if !scored {
		return image.Point{}, fmt.Errorf("%w: no shift brings intensity variation into the overlap of both images", ErrAlignConstant)
	}
	return best, nil
}

// AlignTranslation measures the translation that brings moving onto ref — see
// [TranslationOffset] for the scoring, the bounds, the sign convention and the
// errors — and returns moving shifted by it, so that aligned(x, y) is
// moving(x-dx, y-dy).
//
// The aligned frame is produced by [Warp] with nearest-neighbour sampling: an
// integer shift moves whole pixels, so no interpolation is needed and the
// overlapping pixels come back byte-for-byte. The areas the moving frame never
// covered (a strip at the edge, or the corners an earlier rotation left empty)
// are transparent, so a later comparison can skip them.
//
// The returned point is the same displacement [TranslationOffset] reports.
func AlignTranslation(ref, moving image.Image, maxShift int, opt AlignOptions) (*image.RGBA, image.Point, error) {
	t, err := TranslationOffset(ref, moving, maxShift, opt)
	if err != nil {
		return nil, image.Point{}, err
	}
	b := moving.Bounds()
	// The score compares ref(x, y) with moving(x-tx, y-ty), so the inverse
	// coordinate map Warp samples through is the translation by (-tx, -ty):
	// output (x, y) reads input (x-tx, y-ty), exactly the pair the score
	// measured. Nearest sampling keeps that a whole-pixel copy.
	return Warp(moving, Translation(-float64(t.X), -float64(t.Y)),
		b.Dx(), b.Dy(), InterpNearest, BorderConstant, 0), t, nil
}

// alignNearer reports whether t is the shift to prefer over cur when both
// score the same. The rule is total, so a tie always resolves the same way:
// nearer the origin by Manhattan distance first, then the smaller |dx|, then
// the smaller dx (negative before positive), then the smaller dy.
func alignNearer(t, cur image.Point) bool {
	at, ac := max(t.X, -t.X)+max(t.Y, -t.Y), max(cur.X, -cur.X)+max(cur.Y, -cur.Y)
	if at != ac {
		return at < ac
	}
	if ax, cx := max(t.X, -t.X), max(cur.X, -cur.X); ax != cx {
		return ax < cx
	}
	if t.X != cur.X {
		return t.X < cur.X
	}
	return t.Y < cur.Y
}

// alignLuma returns the Rec. 601 luminance of every pixel of img, row-major and
// relative to the image's own top-left corner, together with the alpha bytes.
// The luminance is kept in floating point: it is a linear function of the
// channels, so an equal per-channel brightness step moves every luminance by
// exactly that step, and ZNCC then sees no difference at all.
//
// Row by row through PixOffset rather than straight down Pix: ToRGBA hands an
// *image.RGBA anchored at the origin back unchanged even when it is a
// sub-image whose Stride is wider than 4*w.
func alignLuma(img image.Image) (lum []float64, alpha []uint8) {
	src := ToRGBA(img)
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	lum = make([]float64, w*h)
	alpha = make([]uint8, w*h)
	for y := 0; y < h; y++ {
		off := src.PixOffset(b.Min.X, b.Min.Y+y)
		row := src.Pix[off : off+4*w]
		for x := 0; x < w; x++ {
			i := 4 * x
			lum[y*w+x] = 0.299*float64(row[i]) + 0.587*float64(row[i+1]) + 0.114*float64(row[i+2])
			alpha[y*w+x] = row[i+3]
		}
	}
	return lum, alpha
}

// alignRange returns how many pixels participate (all of them, or only those
// with alpha 0 excluded), and their smallest and largest lumina. The caller
// uses the count for "nothing to compare" and lo == hi for "constant".
func alignRange(lum []float64, alpha []uint8, exclude bool) (n int, lo, hi float64) {
	for i, v := range lum {
		if exclude && alpha[i] == 0 {
			continue
		}
		if n == 0 {
			lo, hi = v, v
		} else {
			lo, hi = min(lo, v), max(hi, v)
		}
		n++
	}
	return n, lo, hi
}
