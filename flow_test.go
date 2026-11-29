package images

import (
	"image"
	"image/color"
	"math"
	"testing"
)

// flowBase is a deterministic, deliberately ASYMMETRIC AND NON-PERIODIC
// luminance field: three superimposed warped sinusoids whose periods and phases
// differ per axis, so a shift cannot be confused with a mirror or a sign flip.
// The mild quadratic/xy warping matters: a purely periodic field repeats, so a
// small window can find a second minimum a period away and the Gauss-Newton
// iteration is free to converge there. A field that does not repeat has one
// minimum per window, which is what a real game frame looks like.
func flowBase(x, y float64) float64 {
	return 128 + 45*math.Sin(0.5*x+0.004*y*y) + 35*math.Cos(0.35*y-0.004*x*x) + 25*math.Sin(0.27*(x+y)+0.002*x*y)
}

func flowBaseAt(x, y int) float64 {
	return flowBase(float64(x), float64(y))
}

// flowFrame builds an opaque w*h image of the field.
func flowFrame(w, h int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := uint8(math.Round(math.Max(0, math.Min(255, flowBaseAt(x, y)))))
			img.SetRGBA(x, y, color.RGBA{v, v, v, 255})
		}
	}
	return img
}

// flowShiftedRight returns a pair (prev, next) where every pixel of next is the
// field sampled at x-shift: the content has moved RIGHT by shift pixels.
func flowShiftedRight(w, h int, shift float64) (prev, next *image.RGBA) {
	return flowMoved(w, h, shift, 0)
}

// flowMoved returns a pair (prev, next) where the second frame holds the field
// displaced by (dx, dy) pixels. Sampling the continuous field — rather than
// bilinearly resampling the first pixel grid — makes even a sub-pixel motion an
// exact translation of the underlying texture, so the estimate is tested against
// ground truth rather than against a second interpolation error.
func flowMoved(w, h int, dx, dy float64) (prev, next *image.RGBA) {
	prev, next = image.NewRGBA(image.Rect(0, 0, w, h)), image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			a := uint8(math.Round(math.Max(0, math.Min(255, flowBase(float64(x), float64(y))))))
			b := uint8(math.Round(math.Max(0, math.Min(255, flowBase(float64(x)-dx, float64(y)-dy)))))
			prev.SetRGBA(x, y, color.RGBA{a, a, a, 255})
			next.SetRGBA(x, y, color.RGBA{b, b, b, 255})
		}
	}
	return prev, next
}

func flowPix(img *image.RGBA) []uint8 {
	return append([]uint8(nil), img.Pix...)
}

// The headline requirement: a fixed asymmetric texture translated as a whole by
// one pixel to the right must be reported as a one-pixel displacement at every
// trackable point, with positive confidence, and a flat patch in the same frame
// must be reported invalid rather than given a fabricated motion.
func TestOpticalFlowTranslationRightByOne(t *testing.T) {
	const shift = 1.0
	prev, next := flowShiftedRight(40, 30, shift)

	// Add, in the SAME pair, a flat region (right third) and a transparent one
	// (left strip, x < 6). The transparent pixels carry non-zero colour
	// underneath — the colour a cut-out hides — so a path that ignored alpha
	// would find texture there. Every query window is kept clear of both regions,
	// so each textured point sees only the translated texture.
	flat := color.RGBA{90, 90, 90, 255}
	hidden := color.RGBA{40, 10, 70, 0}
	for y := 0; y < 30; y++ {
		for x := 28; x < 40; x++ {
			prev.SetRGBA(x, y, flat)
			next.SetRGBA(x, y, flat)
		}
		for x := 0; x < 6; x++ {
			prev.SetRGBA(x, y, hidden)
			next.SetRGBA(x, y, hidden)
		}
	}
	beforePrev, beforeNext := flowPix(prev), flowPix(next)

	textured := []image.Point{{11, 8}, {14, 10}, {20, 15}, {12, 20}, {18, 22}}
	points := append([]image.Point{}, textured...)
	points = append(points, image.Point{5, 8})   // window in the transparent strip
	points = append(points, image.Point{32, 15}) // flat region

	got, err := OpticalFlow(prev, next, points, 4, 0)
	if err != nil {
		t.Fatalf("OpticalFlow: %v", err)
	}
	if len(got) != len(points) {
		t.Fatalf("got %d vectors, want %d", len(got), len(points))
	}
	for i, p := range textured {
		v := got[i]
		if !v.Valid {
			t.Fatalf("textured point %v reported invalid", p)
		}
		if math.Abs(v.DX-shift) > 0.1 || math.Abs(v.DY) > 0.1 {
			t.Errorf("point %v displacement = (%+.3f, %+.3f), want ~(%g, 0)", p, v.DX, v.DY, shift)
		}
		if v.Confidence <= 0 || v.Confidence > 1 {
			t.Errorf("point %v confidence = %g, want in (0,1]", p, v.Confidence)
		}
	}
	// The transparent and the flat points must be invalid, with NO reported
	// motion and no confidence.
	for _, i := range []int{len(textured), len(textured) + 1} {
		if v := got[i]; v.Valid || v.DX != 0 || v.DY != 0 || v.Confidence != 0 {
			t.Errorf("point %v = %+v, want an invalid zero vector", points[i], v)
		}
	}
	// Tracking must not rewrite either frame.
	if string(beforePrev) != string(flowPix(prev)) || string(beforeNext) != string(flowPix(next)) {
		t.Fatalf("OpticalFlow mutated an input frame")
	}
}

// A sub-pixel shift is estimated to sub-pixel accuracy: the gradient-based
// refinement is not restricted to whole pixels.
func TestOpticalFlowSubpixel(t *testing.T) {
	prev, next := flowShiftedRight(36, 28, 0.4)
	got, err := OpticalFlow(prev, next, []image.Point{{18, 14}}, 4, 0)
	if err != nil {
		t.Fatalf("OpticalFlow: %v", err)
	}
	v := got[0]
	if !v.Valid {
		t.Fatalf("sub-pixel point reported invalid")
	}
	if math.Abs(v.DX-0.4) > 0.1 || math.Abs(v.DY) > 0.1 {
		t.Fatalf("displacement = (%+.3f, %+.3f), want ~(0.4, 0)", v.DX, v.DY)
	}
}

// Motion is recovered in both axes: a vertical shift is reported as (0, dy), and
// a diagonal sub-pixel shift as both components, so a transposed or sign-flipped
// estimate cannot pass the rightward tests above.
func TestOpticalFlowVerticalAndDiagonal(t *testing.T) {
	cases := []struct {
		name     string
		dx, dy   float64
		radius   int
		point    image.Point
		tol      float64
	}{
		{"down one", 0, 1, 4, image.Point{18, 14}, 0.1},
		{"up one", 0, -1, 4, image.Point{18, 14}, 0.1},
		{"diagonal down-right", 1, 1, 5, image.Point{20, 16}, 0.15},
		{"diagonal up-right subpixel", 0.4, -0.3, 5, image.Point{20, 16}, 0.12},
		{"up-left", -1, -1, 5, image.Point{20, 16}, 0.15},
	}
	for _, c := range cases {
		prev, next := flowMoved(40, 32, c.dx, c.dy)
		got, err := OpticalFlow(prev, next, []image.Point{c.point}, c.radius, 0)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		v := got[0]
		if !v.Valid {
			t.Fatalf("%s: point reported invalid", c.name)
		}
		if math.Abs(v.DX-c.dx) > c.tol || math.Abs(v.DY-c.dy) > c.tol {
			t.Errorf("%s: displacement = (%+.3f, %+.3f), want ~(%g, %g)", c.name, v.DX, v.DY, c.dx, c.dy)
		}
	}
}

// A uniform image has no local brightness gradient, so no displacement can be
// recovered: every point is invalid regardless of the frame pair.
func TestOpticalFlowUniformInvalid(t *testing.T) {
	prev := solid(24, 24, color.RGBA{77, 77, 77, 255})
	next := solid(24, 24, color.RGBA{77, 77, 77, 255})
	got, err := OpticalFlow(prev, next, []image.Point{{12, 12}, {5, 5}}, 3, 0)
	if err != nil {
		t.Fatalf("OpticalFlow: %v", err)
	}
	for i, v := range got {
		if v.Valid || v.DX != 0 || v.DY != 0 || v.Confidence != 0 {
			t.Errorf("flat point %d = %+v, want invalid zero", i, v)
		}
	}
}

// A window straddling a cut-out boundary (partly transparent, in prev or where
// it lands in next) is not trackable: the visible edge would pin the patch while
// its interior moved. Alpha 0 means no visible content, so it must yield
// invalid — not the (hidden) colour underneath.
func TestOpticalFlowTransparencyInvalid(t *testing.T) {
	prev, next := flowShiftedRight(32, 32, 1)

	// prev: only the one-pixel cross of the window at (16,16) (radius 3) stays
	// opaque — 13 of its 49 pixels. The centre is one of them, so it is the
	// transparency of the surrounding window pixels, not of the centre, that
	// rejects the point.
	for y := 13; y <= 19; y++ {
		for x := 13; x <= 19; x++ {
			if x != 16 && y != 16 {
				prev.Pix[prev.PixOffset(x, y)+3] = 0
			}
		}
	}
	// next: the neighbourhood around (26,8) is transparent where the window
	// itself sits, so the pre-scan (before any displacement) rejects it.
	for y := 0; y < 14; y++ {
		for x := 18; x < 32; x++ {
			next.Pix[next.PixOffset(x, y)+3] = 0
		}
	}
	// next: around (20,24) the window position is opaque, but the content has
	// moved right by one pixel, so the displaced window's right column (x = 24)
	// lands in a transparent strip. Only the post-displacement opacity test can
	// catch this point.
	for y := 20; y < 29; y++ {
		for x := 24; x < 32; x++ {
			next.Pix[next.PixOffset(x, y)+3] = 0
		}
	}
	// Give every transparent pixel non-zero colour underneath, so a path that
	// ignored alpha could be tempted to track it instead of rejecting the point.
	for _, img := range []*image.RGBA{prev, next} {
		for i := 0; i < len(img.Pix); i += 4 {
			if img.Pix[i+3] == 0 {
				img.Pix[i], img.Pix[i+1], img.Pix[i+2] = uint8(i*7), uint8(i*11), 60
			}
		}
	}

	points := []image.Point{{16, 16}, {26, 8}, {8, 24}, {20, 24}}
	got, err := OpticalFlow(prev, next, points, 3, 0)
	if err != nil {
		t.Fatalf("OpticalFlow: %v", err)
	}
	if got[0].Valid {
		t.Errorf("window straddling transparency reported valid in prev: %+v", got[0])
	}
	if got[1].Valid {
		t.Errorf("window straddling transparency reported valid in next: %+v", got[1])
	}
	if got[3].Valid {
		t.Errorf("window whose displacement enters transparency reported valid: %+v", got[3])
	}
	if !got[2].Valid {
		t.Errorf("opaque textured point reported invalid: %+v", got[2])
	}
}

// The window (and the one-pixel gradient stencil) must fit inside both frames.
// Points at the edge are invalid; a point just far enough inside is valid.
func TestOpticalFlowOutOfBoundsWindow(t *testing.T) {
	prev := flowFrame(20, 20)
	next := flowFrame(20, 20)
	points := []image.Point{
		{0, 10}, {1, 10}, {4, 10}, // left: radius 4 needs x >= 5
		{19, 10}, {14, 10}, // right: radius 4 needs x <= 14
		{10, 0}, {10, 5}, // top: radius 4 needs y >= 5
		{10, 19}, {10, 14}, // bottom
	}
	got, err := OpticalFlow(prev, next, points, 4, 0)
	if err != nil {
		t.Fatalf("OpticalFlow: %v", err)
	}
	wantValid := []bool{false, false, false, false, true, false, true, false, true}
	for i, want := range wantValid {
		if got[i].Valid != want {
			t.Errorf("point %v valid = %v, want %v", points[i], got[i].Valid, want)
		}
	}
}

// A non-origin Bounds makes point coordinates ambiguous; the query reports every
// point invalid rather than tracking in a misread buffer. It is not an error,
// and the frames are not modified.
func TestOpticalFlowNonOriginBoundsInvalid(t *testing.T) {
	prev := image.NewRGBA(image.Rect(5, 7, 29, 27))
	next := image.NewRGBA(image.Rect(5, 7, 29, 27))
	for y := 7; y < 27; y++ {
		for x := 5; x < 29; x++ {
			v := uint8(math.Round(math.Max(0, math.Min(255, flowBaseAt(x, y)))))
			prev.SetRGBA(x, y, color.RGBA{v, v, v, 255})
			next.SetRGBA(x, y, color.RGBA{v, v, v, 255})
		}
	}
	before := flowPix(prev)
	got, err := OpticalFlow(prev, next, []image.Point{{12, 12}}, 3, 0)
	if err != nil {
		t.Fatalf("OpticalFlow: %v", err)
	}
	if got[0].Valid || got[0].DX != 0 || got[0].DY != 0 {
		t.Fatalf("non-origin-bounds point = %+v, want invalid zero", got[0])
	}
	if string(before) != string(flowPix(prev)) {
		t.Fatalf("OpticalFlow mutated a non-origin frame")
	}
}

// maxDisplacement bounds the estimate: a motion beyond the limit is reported
// invalid rather than clamped, while a motion inside it is kept. 0 means no
// bound.
func TestOpticalFlowMaxDisplacement(t *testing.T) {
	prev, next := flowShiftedRight(36, 28, 2)
	p := []image.Point{{18, 14}}

	bounded, err := OpticalFlow(prev, next, p, 5, 0.75)
	if err != nil {
		t.Fatalf("OpticalFlow: %v", err)
	}
	if bounded[0].Valid {
		t.Fatalf("2 px motion escaped a 0.75 px limit: %+v", bounded[0])
	}

	unbounded, err := OpticalFlow(prev, next, p, 5, 0)
	if err != nil {
		t.Fatalf("OpticalFlow: %v", err)
	}
	if !unbounded[0].Valid || math.Abs(unbounded[0].DX-2) > 0.15 {
		t.Fatalf("unbounded 2 px motion = %+v, want valid ~(+2, 0)", unbounded[0])
	}

	// A comfortable limit admits the same motion unchanged.
	wide, err := OpticalFlow(prev, next, p, 5, 3)
	if err != nil {
		t.Fatalf("OpticalFlow: %v", err)
	}
	if !wide[0].Valid || math.Abs(wide[0].DX-2) > 0.15 {
		t.Fatalf("motion inside a 3 px limit = %+v, want valid ~(+2, 0)", wide[0])
	}
}

// A solution that would carry the window off the frame is invalid, even though
// the point itself starts wholly inside it.
func TestOpticalFlowWindowWalksOffFrame(t *testing.T) {
	// Content moves LEFT by 2 px; the point sits at the leftmost trackable
	// column for radius 3 (x=4), so any displacement below about -1 would push
	// the window past column 0.
	prev, next := flowMoved(32, 24, -2, 0)
	got, err := OpticalFlow(prev, next, []image.Point{{4, 12}, {16, 12}}, 3, 0)
	if err != nil {
		t.Fatalf("OpticalFlow: %v", err)
	}
	if got[0].Valid {
		t.Errorf("window that walks off the left edge reported valid: %+v", got[0])
	}
	if !got[1].Valid || math.Abs(got[1].DX+2) > 0.15 {
		t.Errorf("interior leftward motion = %+v, want valid ~(-2, 0)", got[1])
	}
}

// The argument checks, and the no-points case.
func TestOpticalFlowErrorsAndEmpty(t *testing.T) {
	frame := flowFrame(12, 12)
	cases := []struct {
		name    string
		prev    image.Image
		next    image.Image
		radius  int
		maxDisp float64
	}{
		{"nil prev", nil, frame, 2, 0},
		{"nil next", frame, nil, 2, 0},
		{"zero radius", frame, frame, 0, 0},
		{"negative radius", frame, frame, -1, 0},
		{"negative limit", frame, frame, 2, -1},
		{"NaN limit", frame, frame, 2, math.NaN()},
		{"bounds mismatch", frame, flowFrame(13, 12), 2, 0},
	}
	for _, c := range cases {
		if _, err := OpticalFlow(c.prev, c.next, []image.Point{{5, 5}}, c.radius, c.maxDisp); err == nil {
			t.Errorf("%s: expected an error", c.name)
		}
	}

	got, err := OpticalFlow(frame, frame, nil, 2, 0)
	if err != nil {
		t.Fatalf("no points: %v", err)
	}
	if len(got) != 0 {
		t.Fatalf("no points: got %d vectors, want 0", len(got))
	}
}

// The raster-typed façade returns exactly what the image.RGBA entry point does
// for the same pixels, and reads its input frames without touching them.
func TestOpticalFlowRasterFacade(t *testing.T) {
	prevRGBA, nextRGBA := flowShiftedRight(32, 24, 1)
	prev, next := AsRaster(prevRGBA), AsRaster(nextRGBA)
	beforePrev, beforeNext := flowPix(prevRGBA), flowPix(nextRGBA)
	points := []image.Point{{16, 12}, {0, 0}}

	want, err := OpticalFlow(prevRGBA, nextRGBA, points, 3, 0)
	if err != nil {
		t.Fatalf("OpticalFlow: %v", err)
	}
	got, err := OpticalFlowRaster(prev, next, points, 3, 0)
	if err != nil {
		t.Fatalf("OpticalFlowRaster: %v", err)
	}
	if len(got) != len(want) {
		t.Fatalf("got %d vectors, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("point %v: raster %+v != rgba %+v", points[i], got[i], want[i])
		}
	}
	if string(beforePrev) != string(flowPix(prevRGBA)) || string(beforeNext) != string(flowPix(nextRGBA)) {
		t.Fatalf("façade mutated a source frame")
	}
	if _, err := OpticalFlowRaster(prev, next, points, 0, 0); err == nil {
		t.Fatalf("façade did not propagate the radius error")
	}
}

// Non-RGBA inputs are accepted through the same ToRGBA path as every other
// operation.
func TestOpticalFlowNRGBA(t *testing.T) {
	prevRGBA, nextRGBA := flowShiftedRight(28, 24, 1)
	prev, next := image.NewNRGBA(prevRGBA.Bounds()), image.NewNRGBA(nextRGBA.Bounds())
	for y := 0; y < 24; y++ {
		for x := 0; x < 28; x++ {
			prev.SetNRGBA(x, y, color.NRGBAModel.Convert(prevRGBA.RGBAAt(x, y)).(color.NRGBA))
			next.SetNRGBA(x, y, color.NRGBAModel.Convert(nextRGBA.RGBAAt(x, y)).(color.NRGBA))
		}
	}
	got, err := OpticalFlow(prev, next, []image.Point{{14, 12}}, 4, 0)
	if err != nil {
		t.Fatalf("OpticalFlow: %v", err)
	}
	if !got[0].Valid || math.Abs(got[0].DX-1) > 0.1 {
		t.Fatalf("NRGBA displacement = %+v, want valid ~(+1, 0)", got[0])
	}
}
