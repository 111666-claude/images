package images

import (
	"image"
	"image/color"
	"testing"

	"github.com/go-images/images/internal/kernels"
)

// lImage draws a high-contrast L on a black w*h canvas: an opaque white
// vertical bar along the left edge (columns [0,arm)) joined at a right angle to
// a horizontal bar along the bottom edge (rows [h-arm,h)). The only junction of
// two gradient directions is the inner corner around (arm, h-arm); the two arms
// themselves are single straight step edges. The bars reach the image border so
// the shape contains no other corner.
func lImage(w, h, arm int) *image.RGBA {
	src := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := uint8(0)
			if x < arm || y >= h-arm {
				v = 255
			}
			src.SetRGBA(x, y, color.RGBA{v, v, v, 255})
		}
	}
	return src
}

// halfPeak returns half the maximum Harris response of img, a threshold that
// admits the single junction peak while excluding the weaker ridge pixels
// around it (whose responses are well under half the peak on the L images).
func halfPeak(img image.Image, w, h int) float64 {
	rgba := ToRGBA(img)
	resp := kernels.HarrisResponse(rgba.Pix, w, h, 1.0, 0.05)
	var maxR float64
	for _, r := range resp {
		if r > maxR {
			maxR = r
		}
	}
	return maxR / 2
}

func TestHarrisBadArgs(t *testing.T) {
	src := solid(8, 8, color.RGBA{1, 2, 3, 255})
	if _, err := HarrisCorners(src, 0, 0.05, 1); err == nil {
		t.Fatal("expected error for sigma=0")
	}
	if _, err := HarrisCorners(src, -1, 0.05, 1); err == nil {
		t.Fatal("expected error for negative sigma")
	}
	if _, err := HarrisCorners(src, 1, 0, 1); err == nil {
		t.Fatal("expected error for k=0")
	}
	if _, err := HarrisCorners(src, 1, 0.25, 1); err == nil {
		t.Fatal("expected error for k=0.25 (boundary is exclusive)")
	}
	if _, err := HarrisCorners(src, 1, 0.3, 1); err == nil {
		t.Fatal("expected error for k>0.25")
	}
	if _, err := HarrisCorners(src, 1, 0.05, -1); err == nil {
		t.Fatal("expected error for negative threshold")
	}
}

func TestHarrisEmptyBounds(t *testing.T) {
	// A zero-area image has no pixels: return an empty, non-nil slice without
	// touching the (error-only) invalid-parameter paths.
	empty := image.NewRGBA(image.Rect(0, 0, 0, 0))
	got, err := HarrisCorners(empty, 1.0, 0.05, 0)
	if err != nil {
		t.Fatal(err)
	}
	if got == nil || len(got) != 0 {
		t.Fatalf("empty bounds: got %v, want empty non-nil slice", got)
	}
}

func TestHarrisUniformHasNoCorners(t *testing.T) {
	// A flat field has zero gradient everywhere, hence a zero structure tensor
	// and R=0 at every pixel: no corners even with a zero threshold.
	src := solid(16, 16, color.RGBA{100, 100, 100, 255})
	got, err := HarrisCorners(src, 1.0, 0.05, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 0 {
		t.Fatalf("uniform image produced %d corners, want 0: %v", len(got), got)
	}
}

func TestHarrisStraightEdgeHasNoCorners(t *testing.T) {
	// A single vertical step edge has one gradient direction: the Harris
	// response is non-positive (edge/flat) at every pixel, so no corner is
	// reported even at threshold zero. This is the property Sobel lacks — Sobel
	// lights the whole line.
	const w, h = 40, 24
	src := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := uint8(20)
			if x >= w/2 {
				v = 220
			}
			src.SetRGBA(x, y, color.RGBA{v, v, v, 255})
		}
	}
	resp := kernels.HarrisResponse(src.Pix, w, h, 1.0, 0.05)
	for i, r := range resp {
		if r > 0 {
			t.Fatalf("straight edge: positive response %g at pixel %d", r, i)
		}
	}
	got, err := HarrisCorners(src, 1.0, 0.05, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 0 {
		t.Fatalf("single straight edge produced %d corners, want 0: %v", len(got), got)
	}
}

func TestHarrisLCornerJunctionNotArms(t *testing.T) {
	// Fixed high-contrast L: the inner right-angle junction must carry a strong
	// positive response while pixels along the straight arms must not.
	const w, h = 24, 24
	const arm = 6
	src := lImage(w, h, arm)
	resp := kernels.HarrisResponse(src.Pix, w, h, 1.0, 0.05)

	// Locate the response peak; it must sit at the junction neighbourhood.
	var maxR float64
	peakX, peakY := -1, -1
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if r := resp[y*w+x]; r > maxR {
				maxR, peakX, peakY = r, x, y
			}
		}
	}
	if maxR <= 0 {
		t.Fatal("L junction has no positive response")
	}
	if dx := peakX - arm; dx < -2 || dx > 2 {
		t.Fatalf("peak x=%d far from junction column %d", peakX, arm)
	}
	if dy := peakY - (h - arm); dy < -2 || dy > 2 {
		t.Fatalf("peak y=%d far from junction row %d", peakY, h-arm)
	}
	// The straight segments (well away from the junction and the borders) are
	// edges, not corners: their response must be non-positive.
	for _, p := range []struct{ x, y int }{
		{2, h / 2},     // interior of the vertical bar's edge
		{w / 2, h - 2}, // interior of the horizontal bar's edge
		{w - 2, 2},     // flat background corner
	} {
		if r := resp[p.y*w+p.x]; r > 0 {
			t.Fatalf("straight/flat pixel (%d,%d) has positive response %g", p.x, p.y, r)
		}
	}

	// Through the public API, half the peak response leaves exactly one corner —
	// the junction — proving the arm pixels and the 30-something positive ridge
	// pixels around the junction collapse under non-maximum suppression.
	got, err := HarrisCorners(src, 1.0, 0.05, maxR/2)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 {
		t.Fatalf("L image: got %d corners %v, want exactly the junction", len(got), got)
	}
	if got[0].X != peakX || got[0].Y != peakY {
		t.Fatalf("returned corner (%d,%d) != response peak (%d,%d)", got[0].X, got[0].Y, peakX, peakY)
	}
	if got[0].Response != maxR {
		t.Fatalf("returned response %g != peak %g", got[0].Response, maxR)
	}
}

func TestHarrisSortedAndSuppressed(t *testing.T) {
	// On a textured image the output must be response-sorted, thresholded, and
	// free of any pair within the Chebyshev suppression window (sigma=1 ->
	// minDistance 1, a 3x3 exclusion).
	src := benchImage(48, 36)
	got, err := HarrisCorners(src, 1.0, 0.05, 1e6)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) < 2 {
		t.Fatalf("textured image: expected several corners, got %d", len(got))
	}
	for i, c := range got {
		if c.Response <= 1e6 || c.Response <= 0 {
			t.Fatalf("corner %d has sub-threshold/non-positive response %g", i, c.Response)
		}
		if i > 0 {
			prev := got[i-1]
			if prev.Response < c.Response {
				t.Fatalf("corners not response-sorted at %d: %g before %g", i, prev.Response, c.Response)
			}
			if prev.Response == c.Response && (prev.Y > c.Y || (prev.Y == c.Y && prev.X > c.X)) {
				t.Fatalf("tie at %d not broken by raster order: %v before %v", i, prev, c)
			}
		}
		for j := 0; j < i; j++ {
			dx := c.X - got[j].X
			if dx < 0 {
				dx = -dx
			}
			dy := c.Y - got[j].Y
			if dy < 0 {
				dy = -dy
			}
			if dx <= 1 && dy <= 1 {
				t.Fatalf("NMS left adjacent corners %v and %v", got[j], c)
			}
		}
	}
	// Raising the threshold can only remove corners, never add them.
	tighter, err := HarrisCorners(src, 1.0, 0.05, 1e8)
	if err != nil {
		t.Fatal(err)
	}
	if len(tighter) >= len(got) {
		t.Fatalf("higher threshold did not reduce corner count: %d -> %d", len(got), len(tighter))
	}
}

func TestHarrisTransparentRegionQuiet(t *testing.T) {
	// A fully transparent image may carry arbitrary RGB under alpha=0; weighted
	// by coverage, its luminance plane is identically zero, so it must produce
	// no corners regardless of the stored colour.
	src := solid(16, 16, color.RGBA{250, 10, 90, 0})
	got, err := HarrisCorners(src, 1.0, 0.05, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 0 {
		t.Fatalf("transparent image produced %d corners, want 0: %v", len(got), got)
	}

	// An opaque L pasted into an otherwise transparent canvas still detects the
	// junction, and the transparent background contributes no extra corners.
	const w, h = 24, 24
	const arm = 6
	canvas := image.NewRGBA(image.Rect(0, 0, w, h)) // all zeroes: transparent black
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if x < arm || y >= h-arm {
				canvas.SetRGBA(x, y, color.RGBA{255, 255, 255, 255})
			}
		}
	}
	corners, err := HarrisCorners(canvas, 1.0, 0.05, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(corners) == 0 {
		t.Fatal("opaque L on transparent canvas produced no corners")
	}
}

func TestHarrisNarrowImages(t *testing.T) {
	// Degenerate geometries must stay stable: with no extent along one axis,
	// clamp-to-edge addressing zeroes the gradients, so no corners are reported
	// and nothing panics. Includes the single-pixel and 2x2 cases.
	for _, sz := range []struct{ w, h int }{{1, 16}, {16, 1}, {1, 1}, {2, 2}} {
		src := benchImage(sz.w, sz.h)
		got, err := HarrisCorners(src, 1.0, 0.05, 0)
		if err != nil {
			t.Fatalf("%dx%d: unexpected error %v", sz.w, sz.h, err)
		}
		if len(got) != 0 {
			t.Fatalf("%dx%d: got %d corners, want 0", sz.w, sz.h, len(got))
		}
	}
}

func TestHarrisNonOriginBounds(t *testing.T) {
	// A non-origin image is copied into an origin-anchored RGBA: returned
	// coordinates must be relative to the image's own top-left, not its
	// absolute rectangle.
	const w, h = 24, 24
	const arm = 6
	sub := image.NewRGBA(image.Rect(10, 20, 10+w, 20+h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := uint8(0)
			if x < arm || y >= h-arm {
				v = 255
			}
			sub.SetRGBA(10+x, 20+y, color.RGBA{v, v, v, 255})
		}
	}
	got, err := HarrisCorners(sub, 1.0, 0.05, halfPeak(sub, w, h))
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 {
		t.Fatalf("non-origin L: got %d corners, want 1: %v", len(got), got)
	}
	c := got[0]
	if c.X < 0 || c.X >= w || c.Y < 0 || c.Y >= h {
		t.Fatalf("corner (%d,%d) outside local bounds %dx%d", c.X, c.Y, w, h)
	}
	if dx := c.X - arm; dx < -2 || dx > 2 {
		t.Fatalf("corner x=%d far from local junction column %d", c.X, arm)
	}
}

func TestHarrisDoesNotMutateInput(t *testing.T) {
	src := lImage(24, 24, 6)
	before := append([]uint8(nil), src.Pix...)
	if _, err := HarrisCorners(src, 1.0, 0.05, 0); err != nil {
		t.Fatal(err)
	}
	if string(src.Pix) != string(before) {
		t.Fatal("HarrisCorners mutated its input")
	}
}

// BenchmarkHarris measures the full detector (two Gaussian smoothing stages,
// Sobel gradients, structure tensor, response and suppression) at a realistic
// size.
func BenchmarkHarris(b *testing.B) {
	src := benchImage(512, 512)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = HarrisCorners(src, 1.0, 0.05, 1e6)
	}
}
