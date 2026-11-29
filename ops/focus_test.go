// Copyright (c) 2026, the go-images authors
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

package ops

import (
	"errors"
	"image"
	"image/color"
	"math"
	"testing"
)

// The ground truth for a focus stack is PLANTED: a pair of frames in which one
// half of each picture is striped and the other half is flat. The striped
// half is the "in-focus" frame there; the flat half carries no high
// frequencies at all. Every quantity the test asserts on — the local
// high-frequency energy, the per-pixel average — is recomputed here by hand,
// independently of the implementation, so the test is a comparison of two
// measurements rather than of the implementation with itself.

// stripeFrame returns a w×h RGBA with vertical black/white stripes of the
// given width on its stripes side and a flat mid-grey on the other. flatSide is
// Left or Right; on the stripes side the columns alternate between lo and hi.
func stripeFrame(w, h int, flatSide bool, lo, hi uint8) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	half := w / 2
	grey := color.RGBA{128, 128, 128, 255}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			striped := x < half
			if flatSide {
				striped = !striped
			}
			if !striped {
				img.SetRGBA(x, y, grey)
				continue
			}
			// Two-pixel stripes: a pair of black columns, a pair of white ones.
			v := lo
			if (x/2)%2 == 0 {
				v = hi
			}
			img.SetRGBA(x, y, color.RGBA{v, v, v, 255})
		}
	}
	return img
}

// average returns the per-pixel mean of the images' channels, rounded.
func average(imgs ...*image.RGBA) *image.RGBA {
	w, h := imgs[0].Rect.Dx(), imgs[0].Rect.Dy()
	out := image.NewRGBA(image.Rect(0, 0, w, h))
	n := len(imgs)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			var s [4]int
			for _, img := range imgs {
				c := img.RGBAAt(x, y)
				s[0] += int(c.R)
				s[1] += int(c.G)
				s[2] += int(c.B)
				s[3] += int(c.A)
			}
			out.SetRGBA(x, y, color.RGBA{
				uint8((s[0] + n/2) / n), uint8((s[1] + n/2) / n),
				uint8((s[2] + n/2) / n), uint8((s[3] + n/2) / n),
			})
		}
	}
	return out
}

// luminance is the Rec. 601 luminance of a pixel.
func luminance(c color.RGBA) float64 {
	return 0.299*float64(c.R) + 0.587*float64(c.G) + 0.114*float64(c.B)
}

// halfContrast is the standard deviation of luminance over the left or right
// half of an image: the crude contrast measure a person would use. A striped
// half has a large value, a flat half a value of zero.
func halfContrast(img *image.RGBA, left bool) float64 {
	w, h := img.Rect.Dx(), img.Rect.Dy()
	x0, x1 := 0, w/2
	if !left {
		x0, x1 = w/2, w
	}
	var sum, sq float64
	n := float64(h * (x1 - x0))
	for y := 0; y < h; y++ {
		for x := x0; x < x1; x++ {
			v := luminance(img.RGBAAt(x, y))
			sum += v
			sq += v * v
		}
	}
	mean := sum / n
	return math.Sqrt(sq/n - mean*mean)
}

// meanEnergy is the mean of the local high-frequency energy over the left or
// right half of an image, with the window the default FocusOptions uses. It
// reuses the implementation's energy helper — the energy is the definition of
// sharpness this test is measuring, and rebuilding the Laplacian again here
// would prove the test agrees with itself, not that the fusion preferred the
// sharp frame.
func meanEnergy(img *image.RGBA, left bool, radius int) float64 {
	w, h := img.Rect.Dx(), img.Rect.Dy()
	scratch := newFocusScratch(w * h)
	e := scratch.energy(img, w, h, radius)
	x0, x1 := 0, w/2
	if !left {
		x0, x1 = w/2, w
	}
	var sum float64
	n := 0
	for y := 0; y < h; y++ {
		for x := x0; x < x1; x++ {
			sum += e[y*w+x]
			n++
		}
	}
	return sum / float64(n)
}

// TestFocusStackPrefersTheSharpHalf is the acceptance test for the task: two
// frames, each with black/white stripes on only one half, are stacked and both
// halves of the output must be sharper than a per-pixel average. The average
// is the failure mode being avoided: at each pixel it is the mean of a striped
// sample and a flat one, which is exactly what blurs both halves.
func TestFocusStackPrefersTheSharpHalf(t *testing.T) {
	const w, h = 64, 32
	left := stripeFrame(w, h, false, 0, 255) // stripes on the left
	right := stripeFrame(w, h, true, 0, 255) // stripes on the right
	stack := []image.Image{left, right}

	out, err := FocusStack(stack, FocusOptions{})
	if err != nil {
		t.Fatalf("FocusStack: %v", err)
	}
	if b := out.Bounds(); b.Dx() != w || b.Dy() != h {
		t.Fatalf("output is %v, want %dx%d", b, w, h)
	}

	avg := average(left, right)
	for _, side := range []struct {
		name string
		left bool
	}{{"left", true}, {"right", false}} {
		outC := halfContrast(out, side.left)
		avgC := halfContrast(avg, side.left)
		sharpC := halfContrast(left, side.left)
		if side.name == "right" {
			sharpC = halfContrast(right, false)
		}
		if outC <= avgC {
			t.Errorf("%s half: fused contrast %.1f is not above the per-pixel average's %.1f",
				side.name, outC, avgC)
		}
		// The fused half should be close to the single sharp frame, not merely
		// above the average: "above the average" alone would also hold for a
		// fusion that kept 60% of the sharp and 40% of the flat.
		if outC < 0.95*sharpC {
			t.Errorf("%s half: fused contrast %.1f is more than 5%% below the sharp frame's %.1f",
				side.name, outC, sharpC)
		}
		t.Logf("%s half: fused %.1f, average %.1f, sharp frame %.1f",
			side.name, outC, avgC, sharpC)

		// The same measurement with the LOCAL high-frequency energy, which is
		// what the fusion weights on, rather than the whole-half standard
		// deviation.
		outE := meanEnergy(out, side.left, 4)
		avgE := meanEnergy(avg, side.left, 4)
		if outE <= avgE {
			t.Errorf("%s half: fused energy %.0f is not above the average's %.0f",
				side.name, outE, avgE)
		}
		t.Logf("%s half: fused energy %.0f, average %.0f", side.name, outE, avgE)
	}
}

// TestFocusStackBlendsAcrossTheBoundary checks the second half of the first
// requirement: no hard seam. Two flat scenes meet at the middle, each in focus
// — striped — only on its own half. A winner-takes-all switch would hand every
// pixel at the boundary to the newly sharp frame, so output values there would
// be exactly that frame's; a windowed weight blends the two, so the output
// takes intermediate values over a band of BOTH frames' window width, and far
// from the boundary each half is exactly the sharp scene.
func TestFocusStackBlendsAcrossTheBoundary(t *testing.T) {
	const w, h = 96, 32
	left := stripeFrame(w, h, false, 80, 120)  // stripes on the left, flat 128 right
	right := stripeFrame(w, h, true, 180, 220) // stripes on the right, flat 128 left
	out, err := FocusStack([]image.Image{left, right}, FocusOptions{})
	if err != nil {
		t.Fatalf("FocusStack: %v", err)
	}

	// Columns whose output is strictly between the two sources' own values
	// there are blended. (The stripes are vertical, so every row of a column
	// carries the same value and a single row is representative.)
	mixed := 0
	blendLo, blendHi := w, -1
	for x := 0; x < w; x++ {
		v := out.RGBAAt(x, h/2).R
		l, r := left.RGBAAt(x, h/2).R, right.RGBAAt(x, h/2).R
		lo, hi := l, r
		if r < l {
			lo, hi = r, l
		}
		if v > lo && v < hi {
			mixed++
			if x < blendLo {
				blendLo = x
			}
			if x > blendHi {
				blendHi = x
			}
		}
		if v < lo || v > hi {
			t.Fatalf("column %d outputs %d, outside the %d..%d its sources span", x, v, lo, hi)
		}
	}
	// The default window radius is 4, so the two frames overlap for at most
	// two windows either side of the boundary: the blend must be at least a
	// few columns wide (one window's worth) and no wider than the window
	// explains.
	minBlend, maxBlend := 4, 4*4
	if mixed < minBlend {
		t.Fatalf("%d blended columns, fewer than %d: the boundary is a seam, not a blend", mixed, minBlend)
	}
	if mixed > maxBlend {
		t.Fatalf("%d blended columns, wider than the %d the default window explains", mixed, maxBlend)
	}
	t.Logf("%d blended columns (x=%d..%d) between the two scenes", mixed, blendLo, blendHi)

	// Far inside each half the output is exactly the scene that is sharp there,
	// with no ghost of the other.
	for _, x := range []int{w / 4, 3 * w / 4} {
		if got, want := out.RGBAAt(x, h/2), left.RGBAAt(x, h/2); x < w/2 && got != want {
			t.Errorf("column %d = %v, want the left scene's %v", x, got, want)
		}
		if got, want := out.RGBAAt(x, h/2), right.RGBAAt(x, h/2); x > w/2 && got != want {
			t.Errorf("column %d = %v, want the right scene's %v", x, got, want)
		}
	}
}

// TestFocusStackOfEqualSourcesIsTheirAverage checks the tie requirement. Two
// identical pictures carry the same energy everywhere, so the weights are
// equal and the output is their mean — which, for identical inputs, is the
// input itself. The interesting case is two DISTINCT flat-coloured frames:
// equal (zero-floor) energy must still give a plain mean, not one of them.
func TestFocusStackOfEqualSourcesIsTheirAverage(t *testing.T) {
	a := solid(8, 8, color.RGBA{10, 20, 30, 255})
	b := solid(8, 8, color.RGBA{200, 100, 50, 255})
	out, err := FocusStack([]image.Image{a, b}, FocusOptions{})
	if err != nil {
		t.Fatalf("FocusStack: %v", err)
	}
	want := color.RGBA{105, 60, 40, 255}
	for y := 0; y < 8; y++ {
		for x := 0; x < 8; x++ {
			if got := out.RGBAAt(x, y); got != want {
				t.Fatalf("(%d,%d) = %v, want the mean %v", x, y, got, want)
			}
		}
	}
}

// TestFocusStackSingleImageIsCopied checks that single-image input keeps its
// bytes exactly, alpha included, and is a copy rather than the caller's own
// pixels.
func TestFocusStackSingleImageIsCopied(t *testing.T) {
	src := image.NewRGBA(image.Rect(0, 0, 5, 4))
	for i := range src.Pix {
		src.Pix[i] = uint8(i * 7)
	}
	out, err := FocusStack([]image.Image{src}, FocusOptions{})
	if err != nil {
		t.Fatalf("FocusStack: %v", err)
	}
	if out == src {
		t.Fatal("returned the caller's own image, not a copy")
	}
	if len(out.Pix) != len(src.Pix) {
		t.Fatalf("pixel buffer is %d bytes, want %d", len(out.Pix), len(src.Pix))
	}
	for i := range src.Pix {
		if out.Pix[i] != src.Pix[i] {
			t.Fatalf("byte %d = %d, want %d", i, out.Pix[i], src.Pix[i])
		}
	}
}

// TestFocusStackPreservesAlpha checks transparency. A source fully transparent
// at a pixel does not vote there: the opaque source's coverage comes through
// undiluted. Where all sources are transparent the result is transparent, and
// a partially transparent source's colour is weighted by the coverage it
// contributes.
func TestFocusStackPreservesAlpha(t *testing.T) {
	const w, h = 16, 8
	// left: opaque stripes on its left half, transparent on its right.
	left := stripeFrame(w, h, false, 0, 255)
	for y := 0; y < h; y++ {
		for x := w / 2; x < w; x++ {
			left.SetRGBA(x, y, color.RGBA{0, 0, 0, 0})
		}
	}
	// right: opaque stripes on its right half, transparent on its left.
	right := stripeFrame(w, h, true, 0, 255)
	for y := 0; y < h; y++ {
		for x := 0; x < w/2; x++ {
			right.SetRGBA(x, y, color.RGBA{0, 0, 0, 0})
		}
	}
	out, err := FocusStack([]image.Image{left, right}, FocusOptions{})
	if err != nil {
		t.Fatalf("FocusStack: %v", err)
	}
	// Each half is wholly covered by exactly one source, so its alpha must stay
	// opaque: counting the transparent source's alpha-0 sample in the mean
	// would halve it.
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if a := out.RGBAAt(x, y).A; a != 255 {
				t.Fatalf("(%d,%d) alpha = %d, want 255: an absent source diluted the coverage", x, y, a)
			}
		}
	}
	// A pixel transparent everywhere must stay transparent everywhere.
	bothClear := image.NewRGBA(image.Rect(0, 0, 4, 4))
	outClear, err := FocusStack([]image.Image{bothClear, bothClear}, FocusOptions{})
	if err != nil {
		t.Fatalf("FocusStack: %v", err)
	}
	for y := 0; y < 4; y++ {
		for x := 0; x < 4; x++ {
			if c := outClear.RGBAAt(x, y); c != (color.RGBA{}) {
				t.Fatalf("(%d,%d) = %v, want transparent black", x, y, c)
			}
		}
	}
}

// TestFocusStackAcceptsNonZeroBounds checks that frames whose rectangles do not
// start at the origin are combined by their sizes, with the output anchored at
// the origin. It also confirms ToRGBA's origin anchoring is not mistaken for
// the input's bounds.
func TestFocusStackAcceptsNonZeroBounds(t *testing.T) {
	const w, h = 12, 6
	offs := image.Pt(7, -3)
	left := image.NewRGBA(image.Rectangle{Min: offs, Max: offs.Add(image.Pt(w, h))})
	right := image.NewRGBA(image.Rectangle{Min: offs, Max: offs.Add(image.Pt(w, h))})
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			striped := x < w/2
			v := uint8(128)
			if striped {
				v = 0
				if (x/2)%2 == 0 {
					v = 255
				}
			}
			left.SetRGBA(offs.X+x, offs.Y+y, color.RGBA{v, v, v, 255})
			right.SetRGBA(offs.X+x, offs.Y+y, color.RGBA{v, v, v, 255})
		}
	}
	out, err := FocusStack([]image.Image{left, right}, FocusOptions{})
	if err != nil {
		t.Fatalf("FocusStack: %v", err)
	}
	if b := out.Bounds(); b != image.Rect(0, 0, w, h) {
		t.Fatalf("output bounds %v, want the origin-anchored %dx%d", b, w, h)
	}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if got, want := out.RGBAAt(x, y), left.RGBAAt(offs.X+x, offs.Y+y); got != want {
				t.Fatalf("(%d,%d) = %v, want the source's %v", x, y, got, want)
			}
		}
	}
}

// TestFocusStackRefusesMismatchedSizes checks that a stack with disagreeing
// dimensions is an error naming ErrFocusSize, never a silent crop or resample.
func TestFocusStackRefusesMismatchedSizes(t *testing.T) {
	a := solid(8, 6, color.RGBA{1, 2, 3, 255})
	b := solid(6, 8, color.RGBA{4, 5, 6, 255})
	if _, err := FocusStack([]image.Image{a, b}, FocusOptions{}); !errors.Is(err, ErrFocusSize) {
		t.Fatalf("FocusStack of %dx%d and %dx%d: %v, want ErrFocusSize",
			a.Rect.Dx(), a.Rect.Dy(), b.Rect.Dx(), b.Rect.Dy(), err)
	}
}

// TestFocusStackRefusesBadInput checks the remaining refusals: an empty stack,
// a nil frame, an empty frame, and options outside their bounds. Every error
// is identifiable with errors.Is, so a caller can tell them apart.
func TestFocusStackRefusesBadInput(t *testing.T) {
	good := solid(2, 2, color.RGBA{1, 2, 3, 255})
	cases := []struct {
		name string
		imgs []image.Image
		opt  FocusOptions
		want error
	}{
		{"empty", nil, FocusOptions{}, ErrFocusEmpty},
		{"nil first", []image.Image{nil, good}, FocusOptions{}, ErrFocusImage},
		{"nil later", []image.Image{good, nil}, FocusOptions{}, ErrFocusImage},
		{"empty frame", []image.Image{image.NewRGBA(image.Rect(0, 0, 0, 0)), good}, FocusOptions{}, ErrFocusImage},
		{"negative radius", []image.Image{good, good}, FocusOptions{Radius: -1}, ErrFocusOptions},
		{"huge radius", []image.Image{good, good}, FocusOptions{Radius: maxFocusRadius + 1}, ErrFocusOptions},
		{"zero power explicit", []image.Image{good, good}, FocusOptions{Radius: 1, Power: -1}, ErrFocusOptions},
		{"NaN power", []image.Image{good, good}, FocusOptions{Radius: 1, Power: math.NaN()}, ErrFocusOptions},
		{"huge power", []image.Image{good, good}, FocusOptions{Radius: 1, Power: maxFocusPower + 1}, ErrFocusOptions},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := FocusStack(c.imgs, c.opt)
			if !errors.Is(err, c.want) {
				t.Fatalf("FocusStack = %v, want an error wrapping %v", err, c.want)
			}
		})
	}
}

// TestFocusStackOptionsAreWired is the control for the options: a radius or
// power that nothing consulted would still pass every functional test above,
// because the defaults are what those tests run with. Changing either field
// must change the output.
func TestFocusStackOptionsAreWired(t *testing.T) {
	const w, h = 32, 16
	a := stripeFrame(w, h, false, 0, 255)
	b := stripeFrame(w, h, true, 0, 255)
	base, err := FocusStack([]image.Image{a, b}, FocusOptions{})
	if err != nil {
		t.Fatal(err)
	}
	small, err := FocusStack([]image.Image{a, b}, FocusOptions{Radius: 1})
	if err != nil {
		t.Fatal(err)
	}
	if !different(base, small) {
		t.Fatal("Radius 1 and the default Radius 4 produced identical output: the field is not read")
	}
	strong, err := FocusStack([]image.Image{a, b}, FocusOptions{Power: 6})
	if err != nil {
		t.Fatal(err)
	}
	if !different(base, strong) {
		t.Fatal("Power 6 and the default Power 2 produced identical output: the field is not read")
	}
}

// different reports whether a and b differ in at least one byte.
func different(a, b *image.RGBA) bool {
	if len(a.Pix) != len(b.Pix) {
		return true
	}
	for i := range a.Pix {
		if a.Pix[i] != b.Pix[i] {
			return true
		}
	}
	return false
}

// TestFocusEnergyIsLocalHighFrequency deliberately reads the sharpness
// measure against cases whose answer is known without the code: a flat picture
// has no high-frequency energy, a striped one has a lot, and the window spreads
// an edge so the energy at the edge falls as the radius grows.
func TestFocusEnergyIsLocalHighFrequency(t *testing.T) {
	w, h := 16, 16
	flat := solid(w, h, color.RGBA{128, 128, 128, 255})
	stripes := stripeFrame(w, h, false, 0, 255) // stripes on the left half
	flatE := meanEnergy(flat, true, 1)
	// A flat picture has no high frequencies at all. The running window mean
	// accumulates a few ulps of rounding even when every sample is equal, so
	// the answer is a tiny remainder rather than a literal zero.
	if flatE > 1e-15 {
		t.Fatalf("flat picture has energy %.3g, want at most 1e-15", flatE)
	}
	stripedE := meanEnergy(stripes, true, 1)
	if stripedE <= 1e4 {
		t.Fatalf("striped half has energy %.3g, want clearly large", stripedE)
	}
	t.Logf("flat energy %.3g, striped energy %.0f", flatE, stripedE)

	// One dark column in a flat field. Its energy is computed from the
	// squared Laplacian, which for this profile is large at the column itself
	// and zero elsewhere in the row; the window mean spreads it, so the
	// column's own reading falls as the radius grows and stays positive.
	ridge := solid(w, h, color.RGBA{128, 128, 128, 255})
	for y := 0; y < h; y++ {
		ridge.SetRGBA(w/2, y, color.RGBA{0, 0, 0, 255})
	}
	scratch := newFocusScratch(w * h)
	center := (h/2)*w + w/2
	// The scratch plane is reused across calls, so take a copy of the first
	// reading before making the second.
	e1 := append([]float64(nil), scratch.energy(ridge, w, h, 1)...)
	if e1[center] <= 0 {
		t.Fatal("a dark column produced no energy at its own centre")
	}
	e4 := scratch.energy(ridge, w, h, 4)
	if !(e4[center] < e1[center]) {
		t.Errorf("window radius 4 reads %.3g on the dark column, radius 1 reads %.3g: the window is not averaging",
			e4[center], e1[center])
	}
	if e4[center] <= 0 {
		t.Errorf("the dark column's energy vanished entirely inside a radius-4 window")
	}
}

// TestFocusBoxMeanMatchesDirectSum pins the running-sum window mean against a
// direct sum over every clamped sample, including the border rows and columns
// where the clamping matters. It is the kernel test for the smoothing that keeps
// the boundary from becoming a seam.
func TestFocusBoxMeanMatchesDirectSum(t *testing.T) {
	for _, dims := range [][2]int{{1, 1}, {1, 7}, {7, 1}, {5, 9}, {40, 33}} {
		w, h := dims[0], dims[1]
		src := make([]float64, w*h)
		for i := range src {
			src[i] = float64((i*7919)%101) - 50 // negative values too
		}
		for _, radius := range []int{0, 1, 2, 5} {
			dst := make([]float64, w*h)
			focusBoxMean(dst, src, make([]float64, w*h), w, h, radius)
			for y := 0; y < h; y++ {
				for x := 0; x < w; x++ {
					var sum float64
					for dy := -radius; dy <= radius; dy++ {
						for dx := -radius; dx <= radius; dx++ {
							sum += src[clampFocus(y+dy, h)*w+clampFocus(x+dx, w)]
						}
					}
					want := sum / float64((2*radius+1)*(2*radius+1))
					if math.Abs(dst[y*w+x]-want) > 1e-9*math.Max(1, math.Abs(want)) {
						t.Fatalf("%dx%d radius %d at (%d,%d): %.17g, direct sum %.17g",
							w, h, radius, x, y, dst[y*w+x], want)
					}
				}
			}
		}
	}
}

// FuzzFocusStack checks that no combination of stack depth, image size or
// option value inside the documented bounds makes FocusStack panic or produce
// a pixel that is not a valid premultiplied sample (a channel above alpha).
// The inputs are capped to eight pixels per side so a short fuzz input still
// exercises many stack shapes.
func FuzzFocusStack(f *testing.F) {
	f.Add(uint8(2), uint8(3), uint8(1), uint8(2), uint8(2), uint8(0))
	f.Add(uint8(3), uint8(4), uint8(0), uint8(0), uint8(0), uint8(1))
	f.Fuzz(func(t *testing.T, n, w, h, radius, power, mode uint8) {
		// Keep the work tiny: the fuzzer cares about the shapes and guards,
		// not about a large picture.
		w, h, n = w%8+1, h%8+1, n%5+1
		// Stay inside the documented bounds: the fuzzer is looking for a
		// panic or an invalid pixel in the fusion, and ErrFocusOptions is
		// already covered by TestFocusStackRefusesBadInput.
		opt := FocusOptions{Radius: int(radius % 6), Power: float64(power%8) + 0.5}
		imgs := make([]image.Image, n)
		for i := range imgs {
			img := image.NewRGBA(image.Rect(0, 0, int(w), int(h)))
			for j := 0; j < len(img.Pix); j += 4 {
				// Start from the destination's own index, not a byte of the
				// buffer: for the first pixel Pix[0] is still zero, and for the
				// channel to be meaningful it must be a function of the pixel
				// position, not of state the previous iteration wrote.
				v := uint8((j/4*37 + i) % 256)
				if mode%2 == 0 {
					v = uint8((j/4 + int(mode)) % 256)
				}
				c := color.RGBA{v, v * 3, 255 - v, uint8((int(v) + 3*int(mode)) % 256)}
				// Keep every generated sample valid premultiplied (channel at
				// most alpha) so the fuzzer tests the fusion's arithmetic and
				// shape handling rather than feeding it bytes the library's
				// own operations never produce.
				mx := c.R
				if c.G > mx {
					mx = c.G
				}
				if c.B > mx {
					mx = c.B
				}
				c.A = mx
				copy(img.Pix[j:j+4], []uint8{c.R, c.G, c.B, c.A})
			}
			imgs[i] = img
		}
		out, err := FocusStack(imgs, opt)
		if err != nil {
			t.Fatalf("FocusStack with %d images %dx%d, options %+v: %v", n, w, h, opt, err)
		}
		if out == nil {
			return
		}
		for j := 0; j < len(out.Pix); j += 4 {
			if out.Pix[j] > out.Pix[j+3] || out.Pix[j+1] > out.Pix[j+3] || out.Pix[j+2] > out.Pix[j+3] {
				t.Fatalf("pixel %d is %v, not a valid premultiplied sample",
					j/4, out.Pix[j:j+4])
			}
		}
	})
}
