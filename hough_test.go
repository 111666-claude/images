package images

import (
	"image"
	"image/color"
	"math"
	"testing"
)

// edgeMap returns an origin-anchored w*h binary RGBA with the given grid
// coordinates painted white.
func edgeMap(w, h int, pts ...image.Point) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for _, p := range pts {
		img.SetRGBA(p.X, p.Y, color.RGBA{255, 255, 255, 255})
	}
	return img
}

// arcPoints rasterises the circumference of radius r centred at (cx, cy),
// keeping the arc swept from start to start+arc radians. Coordinates are
// rounded to the nearest grid point and deduplicated.
func arcPoints(cx, cy, r int, start, arc float64) []image.Point {
	seen := map[image.Point]struct{}{}
	var pts []image.Point
	steps := int(math.Ceil(arc * float64(r)))
	if steps < 1 {
		steps = 1
	}
	for i := 0; i <= steps; i++ {
		a := start + arc*float64(i)/float64(steps)
		p := image.Pt(cx+int(math.Round(float64(r)*math.Cos(a))),
			cy+int(math.Round(float64(r)*math.Sin(a))))
		if _, ok := seen[p]; ok {
			continue
		}
		seen[p] = struct{}{}
		pts = append(pts, p)
	}
	return pts
}

// ringPoints is the full-circle form of arcPoints.
func ringPoints(cx, cy, r int) []image.Point {
	return arcPoints(cx, cy, r, 0, 2*math.Pi)
}

func TestHoughCirclesBadArgs(t *testing.T) {
	edges := edgeMap(8, 8, image.Pt(3, 3))
	if _, err := HoughCircles(edges, 0, 4, 2); err == nil {
		t.Fatal("expected error for minRadius=0")
	}
	if _, err := HoughCircles(edges, -1, 4, 2); err == nil {
		t.Fatal("expected error for negative minRadius")
	}
	if _, err := HoughCircles(edges, 5, 4, 2); err == nil {
		t.Fatal("expected error for maxRadius < minRadius")
	}
	if _, err := HoughCircles(edges, 1, 4, 0); err == nil {
		t.Fatal("expected error for minVotes=0")
	}
	if _, err := HoughCircles(edges, 1, 4, -2); err == nil {
		t.Fatal("expected error for negative minVotes")
	}
}

func TestHoughCirclesEmptyAndNil(t *testing.T) {
	// An all-black edge map has no voters: nil result, no error.
	got, err := HoughCircles(solid(8, 8, color.RGBA{0, 0, 0, 255}), 1, 4, 2)
	if err != nil {
		t.Fatal(err)
	}
	if got != nil {
		t.Fatalf("empty edge map produced circles: %v", got)
	}
	// A nil image and a zero-sized rectangle are empty rather than errors.
	if got, err := HoughCircles(nil, 1, 4, 2); err != nil || got != nil {
		t.Fatalf("nil image: got %v, %v; want nil, nil", got, err)
	}
	zero := image.NewRGBA(image.Rect(0, 0, 0, 0))
	if got, err := HoughCircles(zero, 1, 4, 2); err != nil || got != nil {
		t.Fatalf("zero-sized image: got %v, %v; want nil, nil", got, err)
	}
	// A threshold nobody can reach also yields nothing.
	edges := edgeMap(7, 7, image.Pt(3, 1), image.Pt(3, 5))
	if got, err := HoughCircles(edges, 1, 3, 100); err != nil || got != nil {
		t.Fatalf("unreachable threshold: got %v, %v; want nil, nil", got, err)
	}
	// Radii beyond the image diagonal can never have an in-image centre: the
	// sweep is capped and the still-valid small-radius search finds nothing.
	if got, err := HoughCircles(edges, 100, 1000, 2); err != nil || got != nil {
		t.Fatalf("oversized radius range: got %v, %v; want nil, nil", got, err)
	}
}

func TestHoughCirclesFourAxisPoints(t *testing.T) {
	// The canonical fixture: the four axial points of a circle centred at
	// (3,3) with radius 2. None of the points has an edge neighbour, so each
	// votes around its whole rasterised ring; only the true centre lies on all
	// four rings.
	edges := edgeMap(7, 7,
		image.Pt(5, 3), // east
		image.Pt(1, 3), // west
		image.Pt(3, 1), // north
		image.Pt(3, 5), // south
	)
	circles, err := HoughCircles(edges, 1, 3, 3)
	if err != nil {
		t.Fatal(err)
	}
	if len(circles) != 1 {
		t.Fatalf("got %d circles %v, want exactly one", len(circles), circles)
	}
	c := circles[0]
	if c.Center != (image.Point{X: 3, Y: 3}) {
		t.Fatalf("centre = %v, want (3,3)", c.Center)
	}
	if c.Radius != 2 {
		t.Fatalf("radius = %d, want 2", c.Radius)
	}
	if c.Support != 4 {
		t.Fatalf("support = %d, want 4 (every fixture point is on the circle)", c.Support)
	}
}

func TestHoughCirclesNonZeroBounds(t *testing.T) {
	// Same four-axial fixture inside a sub-rectangle: centres come back in the
	// input's own coordinate system rather than grid indices.
	const ox, oy = 10, 20
	img := image.NewRGBA(image.Rect(ox, oy, ox+7, oy+7))
	for _, p := range []image.Point{{5, 3}, {1, 3}, {3, 1}, {3, 5}} {
		img.SetRGBA(ox+p.X, oy+p.Y, color.RGBA{255, 255, 255, 255})
	}
	circles, err := HoughCircles(img, 1, 3, 3)
	if err != nil {
		t.Fatal(err)
	}
	if len(circles) != 1 {
		t.Fatalf("got %d circles %v, want exactly one", len(circles), circles)
	}
	if got := circles[0].Center; got != (image.Point{X: ox + 3, Y: oy + 3}) {
		t.Fatalf("centre = %v, want (%d,%d) in input coordinates", got, ox+3, oy+3)
	}
	if circles[0].Radius != 2 || circles[0].Support != 4 {
		t.Fatalf("circle = %+v, want radius 2 support 4", circles[0])
	}
}

func TestHoughCirclesPartialArc(t *testing.T) {
	// A 120-degree arc is enough to recover the full circle: gradient-guided
	// normals all converge on the centre, and the outward votes scatter.
	const cx, cy, r = 20, 20, 12
	pts := arcPoints(cx, cy, r, -math.Pi/3, 2*math.Pi/3)
	edges := edgeMap(40, 40, pts...)
	circles, err := HoughCircles(edges, 9, 15, len(pts)/2)
	if err != nil {
		t.Fatal(err)
	}
	if len(circles) != 1 {
		t.Fatalf("got %d circles %v, want exactly one", len(circles), circles)
	}
	c := circles[0]
	if d := absInt(c.Center.X-cx) + absInt(c.Center.Y-cy); d > 2 {
		t.Fatalf("centre %v too far from (%d,%d)", c.Center, cx, cy)
	}
	if absInt(c.Radius-r) > 1 {
		t.Fatalf("radius %d, want %d ±1", c.Radius, r)
	}
	if c.Support != len(pts) {
		t.Fatalf("support %d, want all %d arc points", c.Support, len(pts))
	}
}

func TestHoughCirclesBorderClipped(t *testing.T) {
	// A circle pressed against the left border loses the clipped part of its
	// ring but must still be found, with support counting only visible pixels.
	const cx, cy, r = 5, 20, 8
	var visible []image.Point
	for _, p := range ringPoints(cx, cy, r) {
		if p.X >= 0 && p.X < 40 && p.Y >= 0 && p.Y < 30 {
			visible = append(visible, p)
		}
	}
	if len(visible) == 0 {
		t.Fatal("test setup: no visible ring points")
	}
	edges := edgeMap(40, 30, visible...)
	circles, err := HoughCircles(edges, 5, 11, len(visible)/3)
	if err != nil {
		t.Fatal(err)
	}
	if len(circles) != 1 {
		t.Fatalf("got %d circles %v, want the one clipped circle", len(circles), circles)
	}
	c := circles[0]
	if absInt(c.Center.X-cx) > 1 || absInt(c.Center.Y-cy) > 1 {
		t.Fatalf("centre %v, want near (%d,%d)", c.Center, cx, cy)
	}
	if absInt(c.Radius-r) > 1 {
		t.Fatalf("radius %d, want %d ±1", c.Radius, r)
	}
	if c.Support != len(visible) {
		t.Fatalf("support %d, want the %d visible ring points", c.Support, len(visible))
	}
}

func TestHoughCirclesMergesAdjacentRadii(t *testing.T) {
	// A complete rasterised ring votes strongly at its true radius and at the
	// neighbouring radii; the local-maximum plus cross-radius merge must leave
	// exactly one circle instead of one per radius.
	const cx, cy, r = 25, 25, 10
	pts := ringPoints(cx, cy, r)
	edges := edgeMap(50, 50, pts...)
	circles, err := HoughCircles(edges, 7, 13, 6)
	if err != nil {
		t.Fatal(err)
	}
	if len(circles) != 1 {
		t.Fatalf("got %d circles %v, want a single merged circle", len(circles), circles)
	}
	c := circles[0]
	if absInt(c.Center.X-cx) > 1 || absInt(c.Center.Y-cy) > 1 {
		t.Fatalf("centre %v, want near (%d,%d)", c.Center, cx, cy)
	}
	if absInt(c.Radius-r) > 1 {
		t.Fatalf("radius %d, want %d ±1", c.Radius, r)
	}
	if c.Support != len(pts) {
		t.Fatalf("support %d, want all %d ring points", c.Support, len(pts))
	}
}

func TestHoughCirclesRankedBySupport(t *testing.T) {
	// Two well-separated rings: the larger circumference has more edge points,
	// so it must rank first, and both circles are returned.
	small := ringPoints(15, 15, 6)
	large := ringPoints(50, 50, 12)
	edges := edgeMap(70, 70, append(small, large...)...)
	circles, err := HoughCircles(edges, 4, 14, 8)
	if err != nil {
		t.Fatal(err)
	}
	if len(circles) != 2 {
		t.Fatalf("got %d circles %v, want two", len(circles), circles)
	}
	if circles[0].Support < circles[1].Support {
		t.Fatalf("circles not ranked by support: %+v before %+v", circles[0], circles[1])
	}
	if circles[0].Radius != 12 || circles[1].Radius != 6 {
		t.Fatalf("order/radii wrong: %+v", circles)
	}
}

func TestHoughCirclesFromCanny(t *testing.T) {
	// End-to-end with the real upstream detector: a filled bright disk on a
	// dark field, Canny edge map, then the radius-limited Hough transform.
	const w, h = 60, 60
	const cx, cy, r = 30, 30, 12
	src := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if (x-cx)*(x-cx)+(y-cy)*(y-cy) <= r*r {
				src.SetRGBA(x, y, color.RGBA{255, 255, 255, 255})
			}
		}
	}
	edges, err := Canny(src, 1.0, 10, 30)
	if err != nil {
		t.Fatal(err)
	}
	var n int
	for i := 0; i < len(edges.Pix); i += 4 {
		if edges.Pix[i] == 255 {
			n++
		}
	}
	if n == 0 {
		t.Fatal("Canny produced no edges for the disk boundary")
	}
	circles, err := HoughCircles(edges, 8, 16, 12)
	if err != nil {
		t.Fatal(err)
	}
	if len(circles) != 1 {
		t.Fatalf("got %d circles %v, want exactly one", len(circles), circles)
	}
	c := circles[0]
	if absInt(c.Center.X-cx) > 1 || absInt(c.Center.Y-cy) > 1 {
		t.Fatalf("centre %v, want near (%d,%d)", c.Center, cx, cy)
	}
	if absInt(c.Radius-r) > 1 {
		t.Fatalf("radius %d, want %d ±1", c.Radius, r)
	}
}

// BenchmarkHoughCircles measures a radius sweep over a Canny-sized edge map
// with several rings, including the orientation pass, accumulators and merge.
func BenchmarkHoughCircles(b *testing.B) {
	var pts []image.Point
	for _, c := range [][3]int{{40, 40, 18}, {120, 60, 12}, {70, 180, 25}, {200, 200, 30}} {
		pts = append(pts, ringPoints(c[0], c[1], c[2])...)
	}
	edges := edgeMap(256, 256, pts...)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = HoughCircles(edges, 8, 32, 12)
	}
}
