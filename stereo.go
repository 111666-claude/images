package images

import (
	"fmt"
	"image"

	"github.com/go-images/images/internal/kernels"
)

// DisparityOptions configures StereoDisparity.
type DisparityOptions struct {
	// MaxDisparity is the largest horizontal shift, in pixels, that the search
	// considers: the left pixel (x, y) is compared with right pixels
	// (x-d, y) for d in [0, MaxDisparity]. It must be positive; a value larger
	// than the image width-1 is reduced to it, because no larger shift can be
	// supported by a window inside the image.
	MaxDisparity int
	// Window is the side length of the square matching window: every candidate
	// shift scores the sum of absolute per-channel differences over the
	// Window-by-Window neighbourhood. It must be odd and positive.
	Window int
}

// DisparityMap is the per-pixel horizontal disparity of a rectified stereo pair.
//
// Disparity[i] is the shift in pixels of pixel i in reading order (row-major,
// with i = y*Width + x), and Valid[i] reports whether it is trusted. Nearer
// objects have larger disparity. Invalid pixels -- occlusions rejected by the
// left-right consistency check, ambiguous or transparent regions, and the
// borders where a full window does not fit -- have Disparity 0 and Valid false.
type DisparityMap struct {
	// Width and Height are the dimensions of the source pair.
	Width, Height int
	// Disparity is the non-negative disparity in pixels for every pixel; it is
	// zero where Valid is false.
	Disparity []int
	// Valid marks the pixels whose Disparity passed the checks.
	Valid []bool
}

// At returns the disparity and validity of the pixel at (x, y). It panics if
// the coordinate is outside the map, matching the bounds behaviour of the
// image types.
func (m *DisparityMap) At(x, y int) (disparity int, valid bool) {
	if x < 0 || x >= m.Width || y < 0 || y >= m.Height {
		panic("images: disparity: coordinate outside map")
	}
	i := y*m.Width + x
	return m.Disparity[i], m.Valid[i]
}

// StereoDisparity estimates the per-pixel horizontal disparity of a rectified
// stereo pair, left and right, for an editor that must know how far a near
// object sits in front of the background.
//
// The two images must have identical dimensions; their content is assumed
// rectified, so a scene point lies on the same row in both and differs only by
// a horizontal shift towards the left image's neighbour (the right pixel at
// (x-d, y) for a left pixel at (x, y)). For every pixel the operation scores
// each candidate shift by the sum of absolute per-channel differences over a
// Window-by-Window block and keeps the cheapest (ties to the smallest shift),
// so depth is resolved locally rather than as one global registration -- which
// would average a near object and the background together and erase the
// parallax between them.
//
// The left-to-right match is then checked against the independent
// right-to-left match: a pixel keeps its disparity only when the right pixel it
// chose chose it back with the same shift. Occluded pixels have no partner in
// the other image and fail this check, so they are marked invalid rather than
// given a fabricated near value. Transparent pixels and border pixels that
// cannot host a full window are invalid as well. The returned Disparity values
// are therefore exactly zero wherever Valid is false.
//
// It returns an error if the images differ in size, if either is empty, if
// MaxDisparity is not positive, or if Window is not odd and positive. It never
// reads outside either image and does not modify them.
func StereoDisparity(left, right image.Image, opt DisparityOptions) (*DisparityMap, error) {
	if opt.MaxDisparity <= 0 {
		return nil, fmt.Errorf("images: disparity: MaxDisparity must be positive, got %d", opt.MaxDisparity)
	}
	if opt.Window <= 0 || opt.Window%2 == 0 {
		return nil, fmt.Errorf("images: disparity: Window must be odd and positive, got %d", opt.Window)
	}
	l := ToRGBA(left)
	r := ToRGBA(right)
	lb, rb := l.Bounds(), r.Bounds()
	if lb.Dx() != rb.Dx() || lb.Dy() != rb.Dy() {
		return nil, fmt.Errorf("images: disparity: left %dx%d and right %dx%d differ in size",
			lb.Dx(), lb.Dy(), rb.Dx(), rb.Dy())
	}
	w, h := lb.Dx(), lb.Dy()
	if w == 0 || h == 0 {
		return nil, fmt.Errorf("images: disparity: empty image %dx%d", w, h)
	}
	m := &DisparityMap{
		Width:     w,
		Height:    h,
		Disparity: make([]int, w*h),
		Valid:     make([]bool, w*h),
	}
	kernels.Disparity(m.Disparity, m.Valid, l.Pix, r.Pix, w, h, opt.MaxDisparity, opt.Window)
	return m, nil
}

// Disparity is the shorthand form of StereoDisparity for the common case of
// just a maximum shift and a window size. See StereoDisparity for the matching
// rule, the left-right consistency check and the errors it can return.
func Disparity(left, right image.Image, maxDisparity, window int) (*DisparityMap, error) {
	return StereoDisparity(left, right, DisparityOptions{MaxDisparity: maxDisparity, Window: window})
}

// DisparityImage renders a DisparityMap as a grey image for inspection: a valid
// pixel's channel value is its disparity scaled so maxDisparity maps to 255
// (near objects are brighter), and an invalid pixel is rendered transparent
// (zero alpha, black). maxDisparity is the same value given to
// StereoDisparity; a value outside [1, Width-1] is reduced to that range, so a
// non-positive or oversized argument does not divide by zero or overflow.
//
// The rendering is a visual aid, not data: read DisparityMap itself when the
// numbers matter, because the scaling to 8 bits is lossy when maxDisparity is
// larger than 255 or not a divisor of 255.
func DisparityImage(m *DisparityMap, maxDisparity int) *image.RGBA {
	// A DisparityMap from StereoDisparity always has Width >= 1, so clamping
	// to Width-1 leaves at least the floor of 1.
	scale := max(maxDisparity, 1)
	scale = min(scale, max(m.Width-1, 1))
	dst := image.NewRGBA(image.Rect(0, 0, m.Width, m.Height))
	for i := 0; i < m.Width*m.Height; i++ {
		if !m.Valid[i] {
			continue // transparent black already
		}
		v := uint8((int64(m.Disparity[i])*255 + int64(scale)/2) / int64(scale))
		j := i * 4
		dst.Pix[j], dst.Pix[j+1], dst.Pix[j+2], dst.Pix[j+3] = v, v, v, 255
	}
	return dst
}
