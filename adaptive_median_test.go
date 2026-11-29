package images

import (
	"bytes"
	"image"
	"image/color"
	"testing"

	"github.com/go-images/images/internal/kernels"
)

// adaptiveMedianNaive is an independent reference for the adaptive median
// filter that mirrors the production semantics but rebuilds every window from
// scratch with explicit clamp-to-edge addressing and a brute-force extrema and
// median scan. The production kernel instead grows one histogram incrementally;
// agreement between the two proves the ring-growth bookkeeping.
func adaptiveMedianNaive(src []uint8, w, h, maxRadius int) []uint8 {
	clamp := func(i, n int) int {
		if i < 0 {
			return 0
		}
		if i >= n {
			return n - 1
		}
		return i
	}
	extremaMedian := func(hist *[256]int, count int) (zmin, zmed, zmax uint8) {
		mid := count / 2
		acc := 0
		zmin, zmax = 255, 0
		medianSet := false
		for v := 0; v < 256; v++ {
			if hist[v] > 0 {
				if uint8(v) < zmin {
					zmin = uint8(v)
				}
				zmax = uint8(v)
			}
			acc += hist[v]
			if !medianSet && acc > mid {
				zmed = uint8(v)
				medianSet = true
			}
		}
		return zmin, zmed, zmax
	}
	dst := make([]uint8, len(src))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			di := (y*w + x) * 4
			for c := 0; c < 3; c++ {
				center := src[di+c]
				var out uint8
				for radius := 1; radius <= maxRadius; radius++ {
					var hist [256]int
					for dy := -radius; dy <= radius; dy++ {
						sy := clamp(y+dy, h)
						for dx := -radius; dx <= radius; dx++ {
							sx := clamp(x+dx, w)
							hist[src[(sy*w+sx)*4+c]]++
						}
					}
					count := (2*radius + 1) * (2*radius + 1)
					zmin, zmed, zmax := extremaMedian(&hist, count)
					if zmin < zmed && zmed < zmax {
						// Level A passes: trustworthy median.
						if zmin < center && center < zmax {
							out = center // Level B: keep a non-impulse centre.
						} else {
							out = zmed
						}
						break
					}
					if radius == maxRadius {
						// Saturated at the cap: keep a non-impulse centre, else
						// take the best available median.
						if zmin < center && center < zmax {
							out = center
						} else {
							out = zmed
						}
					}
				}
				dst[di+c] = out
			}
			dst[di+3] = src[di+3]
		}
	}
	return dst
}

// TestAdaptiveMedianHandComputedPatch is the hand-checked acceptance case from
// the design: a 5x5 field of 100 with the central 3x3 replaced by salt (255)
// and the top-left corner replaced by pepper (0). A fixed 3x3 median cannot
// clear the centre because the whole 3x3 window is 255 (median 255); growing to
// the 5x5 window reaches the 100 background and restores it.
func TestAdaptiveMedianHandComputedPatch(t *testing.T) {
	const n = 5
	src := solid(n, n, color.RGBA{100, 100, 100, 255})
	for y := 1; y <= 3; y++ {
		for x := 1; x <= 3; x++ {
			src.SetRGBA(x, y, color.RGBA{255, 255, 255, 255})
		}
	}
	src.SetRGBA(0, 0, color.RGBA{0, 0, 0, 255})

	// Fixed 3x3 median leaves the salt block as-is: its window is nine 255s.
	fixed, err := Median(src, 1)
	if err != nil {
		t.Fatal(err)
	}
	if got := px(fixed, 2, 2).R; got != 255 {
		t.Fatalf("fixed 3x3 median at centre = %d, want 255 (noise left in place)", got)
	}

	out, err := AdaptiveMedian(src, 2)
	if err != nil {
		t.Fatal(err)
	}
	// Hand calculation at (2,2): the 3x3 window is nine 255s, so A fails
	// (zmed == zmax). The 5x5 window holds sixteen 100s, eight 255s and one 0;
	// the median (13th of 25) is 100, A then B replace the 255 centre with 100.
	if got := px(out, 2, 2); got != (color.RGBA{100, 100, 100, 255}) {
		t.Fatalf("adaptive median centre = %v, want 100 background", got)
	}
	// Every salt pixel of the central block is restored to the background.
	for y := 1; y <= 3; y++ {
		for x := 1; x <= 3; x++ {
			if got := px(out, x, y).R; got != 100 {
				t.Fatalf("salt at (%d,%d) not removed: got %d, want 100", x, y, got)
			}
		}
	}
	// The corner pepper: its 3x3 clamp window is six 100s, two 255s and one 0,
	// median 100, so the 0 centre is replaced by 100 without growing.
	if got := px(out, 0, 0).R; got != 100 {
		t.Fatalf("corner pepper not removed: got %d, want 100", got)
	}
	// Clean background pixels are untouched.
	for _, p := range []struct{ x, y int }{{0, 1}, {4, 4}, {4, 0}, {0, 4}} {
		if got := px(out, p.x, p.y); got != (color.RGBA{100, 100, 100, 255}) {
			t.Fatalf("clean pixel (%d,%d) altered: %v", p.x, p.y, got)
		}
	}
}

// TestAdaptiveMedianMatchesNaive cross-checks the incremental histogram kernel
// against the from-scratch reference over noisy, multi-colour images and every
// odd window cap from 3x3 to 9x9, on both serial and parallel paths.
func TestAdaptiveMedianMatchesNaive(t *testing.T) {
	const w, h = 37, 29
	img := benchImage(w, h)
	// Sprinkle dense salt-and-pepper noise on roughly 30% of the pixels so many
	// windows genuinely need to grow.
	seed := uint32(987654321)
	for i := 0; i < len(img.Pix); i += 4 {
		seed ^= seed << 13
		seed ^= seed >> 17
		seed ^= seed << 5
		if seed%10 < 3 {
			v := uint8(0)
			if seed&1 == 1 {
				v = 255
			}
			img.Pix[i], img.Pix[i+1], img.Pix[i+2] = v, v, v
		}
	}
	run := func(t *testing.T) {
		for _, maxR := range []int{1, 2, 3, 4} {
			got, err := AdaptiveMedian(img, maxR)
			if err != nil {
				t.Fatal(err)
			}
			want := adaptiveMedianNaive(img.Pix, w, h, maxR)
			if !bytes.Equal(got.Pix, want) {
				for i := range want {
					if got.Pix[i] != want[i] {
						t.Fatalf("maxRadius %d: byte %d got %d want %d", maxR, i, got.Pix[i], want[i])
					}
				}
			}
		}
	}
	t.Run("serial", run)
	t.Run("parallel", func(t *testing.T) {
		old := kernels.ParThreshold
		kernels.ParThreshold = 1
		defer func() { kernels.ParThreshold = old }()
		run(t)
	})
}

// TestAdaptiveMedianPreservesDetail proves the second-level rule: a centre that
// is not an impulse is kept even when its window must grow, which is what keeps
// thin lines that a fixed large median would erase.
func TestAdaptiveMedianPreservesDetail(t *testing.T) {
	// A 5x5 field of 100 with a 3x3 salt block whose centre is a single clean
	// 100. At (2,2) the 3x3 window is eight 255s plus the 100 centre: median
	// 255 == zmax, so level A fails and the window grows to 5x5. There the
	// median is 100 (A passes), and the 100 centre is a non-impulse (B passes),
	// so it is preserved rather than taken from the large window.
	src := solid(5, 5, color.RGBA{100, 100, 100, 255})
	for y := 1; y <= 3; y++ {
		for x := 1; x <= 3; x++ {
			src.SetRGBA(x, y, color.RGBA{255, 255, 255, 255})
		}
	}
	src.SetRGBA(2, 2, color.RGBA{100, 100, 100, 255})
	out, err := AdaptiveMedian(src, 2)
	if err != nil {
		t.Fatal(err)
	}
	if got := px(out, 2, 2).R; got != 100 {
		t.Fatalf("non-impulse centre replaced after growth: got %d, want 100", got)
	}
	// The eight salt neighbours are impulses and are replaced by the 100 median.
	for _, p := range []struct{ x, y int }{
		{1, 1}, {2, 1}, {3, 1}, {1, 2}, {3, 2}, {1, 3}, {2, 3}, {3, 3},
	} {
		if got := px(out, p.x, p.y).R; got != 100 {
			t.Fatalf("salt neighbour at (%d,%d) not removed: got %d, want 100", p.x, p.y, got)
		}
	}
}

// TestAdaptiveMedianMaxRadiusOneFallback checks the smallest cap: the decision
// is taken entirely within the 3x3 window, and a non-impulse centre is kept
// while an impulse centre takes the (only available) median.
func TestAdaptiveMedianMaxRadiusOneFallback(t *testing.T) {
	// Centre 100 with two 50s, three 150s and three 200s around it: median 150
	// is non-impulse, and 100 is non-impulse too, so the centre is preserved —
	// unlike a fixed median which would output 150.
	src := image.NewRGBA(image.Rect(0, 0, 3, 3))
	vals := []uint8{
		50, 150, 200,
		150, 100, 200,
		50, 150, 200,
	}
	for i, v := range vals {
		src.SetRGBA(i%3, i/3, color.RGBA{v, v, v, 255})
	}
	out, err := AdaptiveMedian(src, 1)
	if err != nil {
		t.Fatal(err)
	}
	if got := px(out, 1, 1).R; got != 100 {
		t.Fatalf("adaptive median changed a non-impulse centre: got %d, want 100", got)
	}
	fixed, err := Median(src, 1)
	if err != nil {
		t.Fatal(err)
	}
	if got := px(fixed, 1, 1).R; got != 150 {
		t.Fatalf("control: fixed median = %d, want 150", got)
	}
}

// TestAdaptiveMedianSaturatedWindow covers a window entirely occupied by
// impulses: every window up to the cap fails level A, yet the result must be
// deterministic and never read out of range. An all-salt patch stays 255.
func TestAdaptiveMedianSaturatedWindow(t *testing.T) {
	src := solid(5, 5, color.RGBA{255, 255, 255, 255})
	out, err := AdaptiveMedian(src, 2)
	if err != nil {
		t.Fatal(err)
	}
	for y := 0; y < 5; y++ {
		for x := 0; x < 5; x++ {
			if got := px(out, x, y); got != (color.RGBA{255, 255, 255, 255}) {
				t.Fatalf("saturated all-salt window at (%d,%d) unstable: %v", x, y, got)
			}
		}
	}
	// A salt centre whose whole cap window holds only 0/255: B fails, so the
	// fallback median (0, the majority) is used — a stable, defined answer.
	mixed := solid(5, 5, color.RGBA{0, 0, 0, 255})
	for y := 1; y <= 3; y++ {
		for x := 1; x <= 3; x++ {
			mixed.SetRGBA(x, y, color.RGBA{255, 255, 255, 255})
		}
	}
	out2, err := AdaptiveMedian(mixed, 2)
	if err != nil {
		t.Fatal(err)
	}
	want := adaptiveMedianNaive(mixed.Pix, 5, 5, 2)
	if !bytes.Equal(out2.Pix, want) {
		t.Fatalf("saturated mixed window diverged from reference")
	}
}

// TestAdaptiveMedianBadMaxRadius rejects non-positive caps.
func TestAdaptiveMedianBadMaxRadius(t *testing.T) {
	src := solid(3, 3, color.RGBA{1, 2, 3, 4})
	for _, r := range []int{0, -1, -7} {
		if out, err := AdaptiveMedian(src, r); err == nil {
			t.Fatalf("maxRadius %d: expected error, got image %v", r, out.Bounds())
		}
	}
}

// TestAdaptiveMedianEmpty gives an empty (zero-area) image a stable empty
// result rather than panicking.
func TestAdaptiveMedianEmpty(t *testing.T) {
	src := image.NewRGBA(image.Rect(0, 0, 0, 0))
	out, err := AdaptiveMedian(src, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !out.Bounds().Empty() || len(out.Pix) != 0 {
		t.Fatalf("empty input gave non-empty result: bounds %v pix %d", out.Bounds(), len(out.Pix))
	}
}

// TestAdaptiveMedianNonZeroBounds handles an image whose bounds do not start at
// the origin: ToRGBA re-anchors it and the filter addresses the whole field.
func TestAdaptiveMedianNonZeroBounds(t *testing.T) {
	src := image.NewRGBA(image.Rect(10, 20, 15, 25))
	for y := src.Bounds().Min.Y; y < src.Bounds().Max.Y; y++ {
		for x := src.Bounds().Min.X; x < src.Bounds().Max.X; x++ {
			src.SetRGBA(x, y, color.RGBA{100, 100, 100, 255})
		}
	}
	src.SetRGBA(12, 22, color.RGBA{255, 255, 255, 255})
	out, err := AdaptiveMedian(src, 2)
	if err != nil {
		t.Fatal(err)
	}
	if got := out.Bounds(); got != image.Rect(0, 0, 5, 5) {
		t.Fatalf("bounds = %v, want re-anchored 5x5", got)
	}
	if got := px(out, 2, 2).R; got != 100 {
		t.Fatalf("salt in offset image not removed: got %d, want 100", got)
	}
}

// TestAdaptiveMedianAlphaAndGray checks alpha preservation on translucent
// pixels and correct handling of a non-RGBA (grayscale) source.
func TestAdaptiveMedianAlphaAndGray(t *testing.T) {
	src := solid(5, 5, color.RGBA{100, 100, 100, 77})
	src.SetRGBA(2, 2, color.RGBA{255, 255, 255, 128})
	out, err := AdaptiveMedian(src, 2)
	if err != nil {
		t.Fatal(err)
	}
	if got := px(out, 2, 2); got.A != 128 || got.R != 100 {
		t.Fatalf("alpha/colour at impulse wrong: %v, want R=100 A=128", got)
	}
	if got := px(out, 0, 0).A; got != 77 {
		t.Fatalf("alpha of untouched pixel changed: got %d, want 77", got)
	}

	gray := image.NewGray(image.Rect(0, 0, 5, 5))
	for i := range gray.Pix {
		gray.Pix[i] = 100
	}
	gray.SetGray(2, 2, color.Gray{Y: 0})
	gout, err := AdaptiveMedian(gray, 1)
	if err != nil {
		t.Fatal(err)
	}
	if got := px(gout, 2, 2).R; got != 100 {
		t.Fatalf("grayscale pepper not removed: got %d, want 100", got)
	}
	if got := gout.RGBAAt(0, 0); got.A != 255 {
		t.Fatalf("grayscale conversion lost opacity: A=%d", got.A)
	}
}

// TestAdaptiveMedianDoesNotMutate proves the operation is pure: the source
// bytes are identical before and after the call.
func TestAdaptiveMedianDoesNotMutate(t *testing.T) {
	src := benchImage(13, 11)
	seed := uint32(246813579)
	for i := 0; i < len(src.Pix); i += 4 {
		seed ^= seed << 13
		seed ^= seed >> 17
		seed ^= seed << 5
		if seed%10 < 3 {
			v := uint8(0)
			if seed&1 == 1 {
				v = 255
			}
			src.Pix[i], src.Pix[i+1], src.Pix[i+2] = v, v, v
		}
	}
	before := append([]uint8(nil), src.Pix...)
	if _, err := AdaptiveMedian(src, 3); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(src.Pix, before) {
		t.Fatal("AdaptiveMedian mutated its source")
	}
}

// TestAdaptiveMedianSingleRowColumn exercises the degenerate geometries where
// clamp-to-edge collapses one axis; the filter must stay in range and match the
// reference.
func TestAdaptiveMedianSingleRowColumn(t *testing.T) {
	for _, g := range []struct{ w, h int }{{7, 1}, {1, 7}, {1, 1}} {
		src := benchImage(g.w, g.h)
		out, err := AdaptiveMedian(src, 2)
		if err != nil {
			t.Fatal(err)
		}
		want := adaptiveMedianNaive(src.Pix, g.w, g.h, 2)
		if !bytes.Equal(out.Pix, want) {
			t.Fatalf("%dx%d diverged from reference", g.w, g.h)
		}
	}
}

// BenchmarkAdaptiveMedian measures the growing-histogram kernel on a noisy
// image; most pixels stop at 3x3, only impulse-dense neighbourhoods grow.
func BenchmarkAdaptiveMedian(b *testing.B) {
	src := benchImage(512, 512)
	seed := uint32(135792468)
	for i := 0; i < len(src.Pix); i += 4 {
		seed ^= seed << 13
		seed ^= seed >> 17
		seed ^= seed << 5
		if seed%10 < 2 {
			v := uint8(0)
			if seed&1 == 1 {
				v = 255
			}
			src.Pix[i], src.Pix[i+1], src.Pix[i+2] = v, v, v
		}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = AdaptiveMedian(src, 3)
	}
}
