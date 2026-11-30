// Copyright (c) 2026, the go-images authors
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

package ops

import (
	"bytes"
	"errors"
	"image"
	"math/rand"
	"reflect"
	"testing"
)

// maskFrom renders rows of '#' (foreground) and '.' (background) into an
// origin-anchored *image.Gray, so a test shape is readable in the source.
func maskFrom(rows ...string) *image.Gray {
	h := len(rows)
	w := 0
	for _, r := range rows {
		w = max(w, len(r))
	}
	m := image.NewGray(image.Rect(0, 0, w, h))
	for y, r := range rows {
		for x := 0; x < len(r); x++ {
			if r[x] == '#' {
				m.Pix[y*m.Stride+x] = 255
			}
		}
	}
	return m
}

// graphNodeAt returns the node at p, or nil.
func graphNodeAt(g *TopologyGraph, p image.Point) *TopologyNode {
	for i := range g.Nodes {
		if g.Nodes[i].Point == p {
			return &g.Nodes[i]
		}
	}
	return nil
}

func mustGraph(t *testing.T, m *image.Gray) *TopologyGraph {
	t.Helper()
	g, err := CenterlineGraph(m, TopologyOptions{})
	if err != nil {
		t.Fatalf("CenterlineGraph: %v", err)
	}
	return g
}

func TestCenterlineGraphTShape(t *testing.T) {
	g := mustGraph(t, maskFrom(
		"###",
		".#.",
		".#.",
	))
	if len(g.Nodes) != 4 {
		t.Fatalf("nodes = %v, want 4", g.Nodes)
	}
	want := []TopologyNode{
		{ID: 0, Point: image.Pt(0, 0), Degree: 1, Kind: NodeEndpoint},
		{ID: 1, Point: image.Pt(1, 0), Degree: 3, Kind: NodeJunction},
		{ID: 2, Point: image.Pt(2, 0), Degree: 1, Kind: NodeEndpoint},
		{ID: 3, Point: image.Pt(1, 2), Degree: 1, Kind: NodeEndpoint},
	}
	if !reflect.DeepEqual(g.Nodes, want) {
		t.Fatalf("nodes = %+v\nwant %+v", g.Nodes, want)
	}
	if len(g.Edges) != 3 {
		t.Fatalf("edges = %d, want 3", len(g.Edges))
	}
	// Reading order of start nodes, then north/east/south/west. The arm to the
	// right is one edge (from the junction east to its endpoint); the arm's
	// west adjacency belongs to that same edge, so the endpoint does not emit
	// a second copy.
	wantEdges := []struct {
		start, end int
		pixels     []image.Point
		closed     bool
	}{
		{0, 1, []image.Point{{0, 0}, {1, 0}}, false},
		{1, 2, []image.Point{{1, 0}, {2, 0}}, false},
		{1, 3, []image.Point{{1, 0}, {1, 1}, {1, 2}}, false},
	}
	for i, w := range wantEdges {
		e := g.Edges[i]
		got := struct {
			start, end int
			pixels     []image.Point
			closed     bool
		}{e.Start, e.End, e.Pixels, e.Closed}
		if !reflect.DeepEqual(got, w) {
			t.Errorf("edge %d = %+v, want %+v", i, got, w)
		}
		if e.ID != i {
			t.Errorf("edge %d ID = %d", i, e.ID)
		}
	}
	checkEdgeCoverage(t, maskFrom("###", ".#.", ".#."), g)
}

func TestCenterlineGraphSquareRing(t *testing.T) {
	// A 3x3 hollow square: every pixel has degree 2, so the ring has no
	// endpoint or junction of its own and must not be lost.
	m := maskFrom(
		"###",
		"#.#",
		"###",
	)
	g := mustGraph(t, m)
	if len(g.Nodes) != 1 {
		t.Fatalf("nodes = %+v, want the single loop anchor", g.Nodes)
	}
	if n := g.Nodes[0]; n.Point != (image.Pt(0, 0)) || n.Degree != 2 || n.Kind != NodeLoop {
		t.Fatalf("loop anchor = %+v, want (0,0) degree 2 NodeLoop", n)
	}
	if len(g.Edges) != 1 {
		t.Fatalf("edges = %d, want one closed ring", len(g.Edges))
	}
	e := g.Edges[0]
	if !e.Closed || e.Start != 0 || e.End != 0 {
		t.Fatalf("ring edge = %+v, want closed at node 0", e)
	}
	if len(e.Pixels) != 9 {
		t.Fatalf("ring has %d pixel steps, want 9 (8 pixels + the closing repeat)", len(e.Pixels))
	}
	if e.Pixels[0] != e.Pixels[len(e.Pixels)-1] {
		t.Fatalf("closed ring does not end where it starts: %v", e.Pixels)
	}
	checkEdgeCoverage(t, m, g)
}

func TestCenterlineGraphTwoSegments(t *testing.T) {
	m := maskFrom(
		"###",
		"...",
		"##.",
	)
	g := mustGraph(t, m)
	// A 3-pixel row is two endpoints and one edge; a 2-pixel row is two
	// endpoints and one edge. Reading order numbers them: (0,0), (2,0), the
	// junctionless interior is not a node, then (0,2), (1,2).
	var got []image.Point
	for _, n := range g.Nodes {
		got = append(got, n.Point)
	}
	want := []image.Point{{0, 0}, {2, 0}, {0, 2}, {1, 2}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("node points = %v, want %v", got, want)
	}
	for _, n := range g.Nodes {
		if n.Kind != NodeEndpoint || n.Degree != 1 {
			t.Errorf("node %+v, want a degree-1 endpoint", n)
		}
	}
	if len(g.Edges) != 2 {
		t.Fatalf("edges = %d, want 2", len(g.Edges))
	}
	if e := g.Edges[0]; e.Start != 0 || e.End != 1 || e.Closed || len(e.Pixels) != 3 {
		t.Errorf("first segment = %+v", e)
	}
	if e := g.Edges[1]; e.Start != 2 || e.End != 3 || e.Closed || len(e.Pixels) != 2 {
		t.Errorf("second segment = %+v", e)
	}
	checkEdgeCoverage(t, m, g)
}

func TestCenterlineGraphIsolatedAndDiagonal(t *testing.T) {
	// An isolated pixel is a node of degree 0; two pixels touching only at a
	// corner are NOT connected by four-connectivity, so they are two isolated
	// nodes, not one diagonal path.
	m := maskFrom(
		"#..",
		".#.",
		"..#",
	)
	g := mustGraph(t, m)
	if len(g.Nodes) != 3 || len(g.Edges) != 0 {
		t.Fatalf("graph = %+v, want three isolated nodes and no edge", g)
	}
	for _, n := range g.Nodes {
		if n.Kind != NodeIsolated || n.Degree != 0 {
			t.Errorf("node %+v, want isolated degree 0", n)
		}
	}
}

func TestCenterlineGraphBorderAndNonZeroBounds(t *testing.T) {
	// A line that starts in the corner and runs along the top border: its ends
	// are still plain endpoints, and nothing is clipped away.
	m := maskFrom("####")
	g := mustGraph(t, m)
	if len(g.Nodes) != 2 || len(g.Edges) != 1 {
		t.Fatalf("border line graph = %+v", g)
	}
	for _, n := range g.Nodes {
		if n.Kind != NodeEndpoint || n.Degree != 1 {
			t.Errorf("border node = %+v", n)
		}
	}

	// The same L (a 3-pixel bar with a 2-pixel drop) in a sub-image with a
	// non-zero origin must come back in the image's own coordinates. The corner
	// is degree 2 and is not a node: the whole shape is one edge.
	src := maskFrom(
		"....",
		".###",
		".#..",
		"....",
	)
	sub := src.SubImage(image.Rect(1, 1, 4, 3)).(*image.Gray)
	g = mustGraph(t, sub)
	if len(g.Nodes) != 2 || len(g.Edges) != 1 {
		t.Fatalf("sub-image graph = %+v, want 2 nodes and 1 edge", g)
	}
	if g.Nodes[0].Point != image.Pt(3, 1) || g.Nodes[1].Point != image.Pt(1, 2) {
		t.Errorf("sub-image nodes = %v, want (3,1) and (1,2)", g.Nodes)
	}
	e := g.Edges[0]
	if len(e.Pixels) != 4 || e.Pixels[0] != image.Pt(3, 1) || e.Pixels[3] != image.Pt(1, 2) {
		t.Errorf("sub-image edge = %v", e.Pixels)
	}
	for _, n := range g.Nodes {
		if n.Point.X < 1 || n.Point.Y < 1 || n.Point.X > 3 || n.Point.Y > 2 {
			t.Errorf("node %v is not in the sub-image's coordinates", n.Point)
		}
	}
	for _, e := range g.Edges {
		for _, p := range e.Pixels {
			if p.X < 1 || p.Y < 1 || p.X > 3 || p.Y > 2 {
				t.Errorf("edge pixel %v is not in the sub-image's coordinates", p)
			}
		}
	}
}

func TestCenterlineGraphInputUnchanged(t *testing.T) {
	m := maskFrom(
		"..#..",
		"..#..",
		"#####",
		"..#..",
		"..#..",
	)
	// Give it a non-zero origin and a stride wider than the width so the
	// sub-image path is exercised too.
	big := image.NewGray(image.Rect(0, 0, 7, 7))
	sub := big.SubImage(image.Rect(1, 1, 6, 6)).(*image.Gray)
	copy(sub.Pix, m.Pix)
	before := append([]byte(nil), sub.Pix...)
	if _, err := CenterlineGraph(sub, TopologyOptions{}); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(before, sub.Pix) {
		t.Fatalf("input mask was modified")
	}
}

func TestCenterlineGraphEmptyAndBlank(t *testing.T) {
	for _, m := range []*image.Gray{
		image.NewGray(image.Rect(0, 0, 0, 0)),
		image.NewGray(image.Rect(0, 0, 5, 4)),
		image.NewGray(image.Rect(3, 3, 3, 9)),
	} {
		g, err := CenterlineGraph(m, TopologyOptions{})
		if err != nil {
			t.Fatalf("%v: %v", m.Bounds(), err)
		}
		if g == nil || len(g.Nodes) != 0 || len(g.Edges) != 0 {
			t.Errorf("%v: graph = %+v, want empty", m.Bounds(), g)
		}
	}
}

func TestCenterlineGraphLimits(t *testing.T) {
	m := maskFrom(
		"#####",
		"#.###",
		"#####",
		"..#..",
		"..#..",
	)
	if _, err := CenterlineGraph(m, TopologyOptions{MaxPixels: 24}); !errors.Is(err, ErrTopologyLimit) {
		t.Errorf("pixels: %v", err)
	}
	if _, err := CenterlineGraph(m, TopologyOptions{MaxNodes: 2}); !errors.Is(err, ErrTopologyLimit) {
		t.Errorf("nodes: %v", err)
	}
	if _, err := CenterlineGraph(m, TopologyOptions{MaxEdges: 2}); !errors.Is(err, ErrTopologyLimit) {
		t.Errorf("edges: %v", err)
	}
	for _, o := range []TopologyOptions{{MaxPixels: -1}, {MaxNodes: -1}, {MaxEdges: -1}} {
		if _, err := CenterlineGraph(m, o); !errors.Is(err, ErrTopologyOptions) {
			t.Errorf("%+v: %v", o, err)
		}
	}
	// A width beyond int coordinates is refused even when MaxPixels allows it;
	// the check precedes any read of Pix, so no memory is needed.
	wide := &image.Gray{Rect: image.Rect(0, 0, 1<<30+1, 1)}
	if _, err := CenterlineGraph(wide, TopologyOptions{MaxPixels: 1 << 40}); !errors.Is(err, ErrTopologyLimit) {
		t.Errorf("wide: %v", err)
	}
	// A 3x3 hollow square is a single ring: its only node is the anchor, so a
	// node bound of 1 admits it and a bound of 0 (after defaults) is refused
	// only by the pixel bound above. An edge bound of 1 admits it too; the
	// edge bound is checked before the trace, and the ring is one edge.
	ring := maskFrom(
		"###",
		"#.#",
		"###",
	)
	if _, err := CenterlineGraph(ring, TopologyOptions{MaxNodes: 1}); err != nil {
		t.Errorf("ring with MaxNodes 1: %v", err)
	}
	if _, err := CenterlineGraph(ring, TopologyOptions{MaxEdges: 1}); err != nil {
		t.Errorf("ring with MaxEdges 1: %v", err)
	}
	// A ring anchor beyond the node bound fails in the ring pass: two rings
	// need two anchors, and a bound of 1 admits only the first.
	twoRings := maskFrom(
		"###.###",
		"#.#.#.#",
		"###.###",
	)
	if _, err := CenterlineGraph(twoRings, TopologyOptions{MaxNodes: 1}); !errors.Is(err, ErrTopologyLimit) {
		t.Errorf("two rings with MaxNodes 1: %v", err)
	}
	if _, err := CenterlineGraph(twoRings, TopologyOptions{MaxEdges: 1}); !errors.Is(err, ErrTopologyLimit) {
		t.Errorf("two rings with MaxEdges 1: %v", err)
	}
	if _, err := CenterlineGraph(nil, TopologyOptions{}); !errors.Is(err, ErrTopologyOptions) {
		t.Errorf("nil: %v", err)
	}
}

func TestNodeKindString(t *testing.T) {
	for k, want := range map[NodeKind]string{
		NodeEndpoint: "endpoint",
		NodeJunction: "junction",
		NodeIsolated: "isolated",
		NodeLoop:     "loop",
		NodeKind(9):  "NodeKind(9)",
	} {
		if got := k.String(); got != want {
			t.Errorf("NodeKind(%d).String() = %q, want %q", int(k), got, want)
		}
	}
}

// checkEdgeCoverage asserts the invariants every graph must keep: consecutive
// pixels are four-neighbours, only the two ends of an open edge are nodes, each
// foreground adjacency appears in exactly one edge, and the node degrees match
// the mask.
func checkEdgeCoverage(t *testing.T, m *image.Gray, g *TopologyGraph) {
	t.Helper()
	b := m.Bounds()
	w, h := b.Dx(), b.Dy()
	deg := func(x, y int) int {
		if x < 0 || y < 0 || x >= w || y >= h || m.Pix[y*m.Stride+x] == 0 {
			return -1
		}
		d := 0
		for _, s := range topologyStep {
			nx, ny := x+s.X, y+s.Y
			if nx >= 0 && ny >= 0 && nx < w && ny < h && m.Pix[ny*m.Stride+nx] != 0 {
				d++
			}
		}
		return d
	}
	isNode := map[image.Point]bool{}
	for _, n := range g.Nodes {
		p := n.Point.Sub(b.Min)
		if got := deg(p.X, p.Y); got != n.Degree {
			t.Errorf("node %v degree = %d, mask says %d", n.Point, n.Degree, got)
		}
		isNode[p] = true
	}
	// Every adjacency, as an unordered pair of micro-pixel coordinates.
	type pair struct{ a, b image.Point }
	seen := map[pair]int{}
	for _, e := range g.Edges {
		if len(e.Pixels) < 2 {
			t.Fatalf("edge %d has %d pixels", e.ID, len(e.Pixels))
		}
		first := e.Pixels[0].Sub(b.Min)
		last := e.Pixels[len(e.Pixels)-1].Sub(b.Min)
		if g.Nodes[e.Start].Point.Sub(b.Min) != first {
			t.Errorf("edge %d starts at %v but Start node is %v", e.ID, first, g.Nodes[e.Start].Point)
		}
		if g.Nodes[e.End].Point.Sub(b.Min) != last {
			t.Errorf("edge %d ends at %v but End node is %v", e.ID, last, g.Nodes[e.End].Point)
		}
		if e.Closed != (e.Start == e.End) {
			t.Errorf("edge %d Closed = %v but Start %d End %d", e.ID, e.Closed, e.Start, e.End)
		}
		for i := 0; i+1 < len(e.Pixels); i++ {
			a := e.Pixels[i].Sub(b.Min)
			c := e.Pixels[i+1].Sub(b.Min)
			dx, dy := c.X-a.X, c.Y-a.Y
			if dx*dx+dy*dy != 1 {
				t.Fatalf("edge %d step %v -> %v is not a four-neighbour step", e.ID, a, c)
			}
			// Neither end may be repeated except the one closing step of a ring.
			if i > 0 && a == first && !(e.Closed && i == len(e.Pixels)-2) {
				t.Errorf("edge %d revisits its start at step %d", e.ID, i)
			}
			key := pair{a, c}
			if key.a.X > key.b.X || (key.a.X == key.b.X && key.a.Y > key.b.Y) {
				key = pair{c, a}
			}
			seen[key]++
		}
		if !e.Closed {
			for i := 1; i < len(e.Pixels)-1; i++ {
				if isNode[e.Pixels[i].Sub(b.Min)] {
					t.Errorf("edge %d passes through node %v", e.ID, e.Pixels[i])
				}
			}
		}
	}
	// Every adjacency of the mask must be covered exactly once.
	total := 0
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if m.Pix[y*m.Stride+x] == 0 {
				continue
			}
			for _, s := range []image.Point{{X: 1}, {Y: 1}} {
				nx, ny := x+s.X, y+s.Y
				if nx < w && ny < h && m.Pix[ny*m.Stride+nx] != 0 {
					total++
					if seen[pair{image.Pt(x, y), image.Pt(nx, ny)}] != 1 {
						t.Fatalf("adjacency (%d,%d)-(%d,%d) covered %d times", x, y, nx, ny, seen[pair{image.Pt(x, y), image.Pt(nx, ny)}])
					}
				}
			}
		}
	}
	if covered := len(seen); covered != total {
		t.Fatalf("edges cover %d adjacencies, mask has %d", covered, total)
	}
}

// TestCenterlineGraphRandomInvariants runs the coverage check and the
// numbering rules on random masks, including non-zero origins and strides
// wider than the width.
func TestCenterlineGraphRandomInvariants(t *testing.T) {
	r := rand.New(rand.NewSource(7))
	for i := 0; i < 300; i++ {
		w, h := 1+r.Intn(24), 1+r.Intn(24)
		m := image.NewGray(image.Rect(r.Intn(5)-2, r.Intn(5)-2, 0, 0))
		m.Rect.Max = m.Rect.Min.Add(image.Pt(w, h))
		m.Stride = w + r.Intn(3)
		m.Pix = make([]uint8, m.Stride*h)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				if r.Float64() < []float64{0.2, 0.5, 0.8}[i%3] {
					m.Pix[y*m.Stride+x] = 1 + uint8(r.Intn(255))
				}
			}
		}
		g, err := CenterlineGraph(m, TopologyOptions{})
		if err != nil {
			t.Fatalf("case %d: %v", i, err)
		}
		checkEdgeCoverage(t, m, g)
		// Node IDs and edge IDs are their slice indices, in order.
		for j, n := range g.Nodes {
			if n.ID != j {
				t.Fatalf("case %d: node %d has ID %d", i, j, n.ID)
			}
			if j > 0 {
				a, b := g.Nodes[j-1].Point, n.Point
				if a.Y > b.Y || (a.Y == b.Y && a.X >= b.X) {
					t.Fatalf("case %d: nodes not in reading order: %v then %v", i, a, b)
				}
			}
		}
		for j, e := range g.Edges {
			if e.ID != j {
				t.Fatalf("case %d: edge %d has ID %d", i, j, e.ID)
			}
			if j > 0 {
				a, b := g.Edges[j-1], e
				if a.Start > b.Start {
					t.Fatalf("case %d: edges not ordered by start node", i)
				}
			}
		}
		// Running the same mask again is byte-for-byte identical.
		again, _ := CenterlineGraph(m, TopologyOptions{})
		if !reflect.DeepEqual(g, again) {
			t.Fatalf("case %d: two runs differ", i)
		}
	}
}

func TestCenterlineGraphNodeCountsAllDegreeTwoRing(t *testing.T) {
	// A 60-pixel ring (a long hollow rectangle) exercises the anchor choice on
	// something larger than a 3x3 hole.
	var rows []string
	rows = append(rows, "#######")
	for i := 0; i < 3; i++ {
		rows = append(rows, "#.....#")
	}
	rows = append(rows, "#######")
	m := maskFrom(rows...)
	g := mustGraph(t, m)
	if len(g.Nodes) != 1 || g.Nodes[0].Kind != NodeLoop || g.Nodes[0].Point != image.Pt(0, 0) {
		t.Fatalf("nodes = %+v, want one loop anchor at (0,0)", g.Nodes)
	}
	if len(g.Edges) != 1 || !g.Edges[0].Closed || len(g.Edges[0].Pixels) != 21 {
		t.Fatalf("edges = %+v, want one closed 20-step ring", g.Edges)
	}
	checkEdgeCoverage(t, m, g)
}

func TestCenterlineGraphPlusAndLollipop(t *testing.T) {
	// A plus sign is a degree-4 junction with four degree-1 arms.
	m := maskFrom(
		"..#..",
		"..#..",
		"#####",
		"..#..",
		"..#..",
	)
	g := mustGraph(t, m)
	junctions := 0
	for _, n := range g.Nodes {
		if n.Point == image.Pt(2, 2) {
			if n.Kind != NodeJunction || n.Degree != 4 {
				t.Fatalf("centre = %+v, want degree-4 junction", n)
			}
			junctions++
		}
	}
	if junctions != 1 || len(g.Edges) != 4 {
		t.Fatalf("plus: %d junctions, %d edges; want 1 and 4", junctions, len(g.Edges))
	}
	checkEdgeCoverage(t, m, g)

	// A ring attached to a stem at one pixel: that pixel is a degree-3
	// junction, and the ring becomes one closed edge that returns to it. The
	// ring has no node of its own, so nothing is lost and no adjacency is
	// counted twice.
	loop := maskFrom(
		".###.",
		".#.#.",
		".###.",
		"..#..",
		"..#..",
	)
	g = mustGraph(t, loop)
	if len(g.Nodes) != 2 || len(g.Edges) != 2 {
		t.Fatalf("lollipop graph = %+v, want 2 nodes and 2 edges", g)
	}
	if n := graphNodeAt(g, image.Pt(2, 2)); n == nil || n.Kind != NodeJunction || n.Degree != 3 {
		t.Fatalf("lollipop junction = %+v, want degree-3 junction at (2,2)", n)
	}
	closed := 0
	for _, e := range g.Edges {
		if e.Closed {
			closed++
		}
	}
	if closed != 1 {
		t.Fatalf("lollipop has %d closed edges, want 1", closed)
	}
	checkEdgeCoverage(t, loop, g)
}

func TestCenterlineGraphForwarder(t *testing.T) {
	// The root package must expose the same entry point; this test lives in
	// ./ops only to keep the shape helpers close by. The forwarder identity is
	// covered by TestForwardersAreIdentity in the root package.
	m := maskFrom("###", ".#.")
	want := mustGraph(t, m)
	got, err := CenterlineGraph(m, TopologyOptions{})
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("CenterlineGraph is not deterministic: %v %v", got, err)
	}
}

func FuzzCenterlineGraph(f *testing.F) {
	f.Add(uint8(2), uint8(2), []byte{1, 0, 0, 1})
	f.Add(uint8(3), uint8(3), []byte{1, 1, 1, 1, 0, 1, 1, 1, 1})
	f.Add(uint8(1), uint8(1), []byte{255})
	f.Add(uint8(0), uint8(5), []byte{})
	f.Fuzz(func(t *testing.T, w, h uint8, pix []byte) {
		m := image.NewGray(image.Rect(0, 0, int(w), int(h)))
		copy(m.Pix, pix)
		before := append([]byte(nil), m.Pix...)
		g, err := CenterlineGraph(m, TopologyOptions{})
		if err != nil {
			t.Fatalf("%dx%d: %v", w, h, err)
		}
		// bytes.Equal, not reflect.DeepEqual: a zero-width image has an empty
		// but non-nil Pix, while the snapshot is nil, and DeepEqual would call
		// that a modification.
		if !bytes.Equal(before, m.Pix) {
			t.Fatalf("%dx%d: input modified", w, h)
		}
		checkEdgeCoverage(t, m, g)
		// Every node is either a non-degree-2 pixel or a loop anchor, and a
		// loop anchor is only used when its component is a pure ring.
		for _, n := range g.Nodes {
			if n.Kind == NodeLoop {
				continue
			}
			if n.Degree == 2 {
				t.Fatalf("%dx%d: non-loop node %v has degree 2", w, h, n.Point)
			}
		}
	})
}

// TestCenterlineGraphNodeSetIsComplete checks the one property the coverage
// helper cannot see: every non-degree-2 foreground pixel is a node, and a
// component of only degree-2 pixels contributes exactly one loop anchor.
func TestCenterlineGraphNodeSetIsComplete(t *testing.T) {
	r := rand.New(rand.NewSource(11))
	for i := 0; i < 300; i++ {
		w, h := 1+r.Intn(20), 1+r.Intn(20)
		m := image.NewGray(image.Rect(0, 0, w, h))
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				if r.Float64() < 0.5 {
					m.Pix[y*m.Stride+x] = 255
				}
			}
		}
		b := m.Bounds()
		deg := map[image.Point]int{}
		var fg []image.Point
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				if m.Pix[y*m.Stride+x] == 0 {
					continue
				}
				p := image.Pt(x, y)
				fg = append(fg, p)
				for _, s := range topologyStep {
					q := p.Add(s)
					if q.In(b) && m.Pix[q.Y*m.Stride+q.X] != 0 {
						deg[p]++
					}
				}
			}
		}
		want := map[image.Point]bool{}
		for _, p := range fg {
			if deg[p] != 2 {
				want[p] = true
			}
		}
		// A connected component with NO non-degree-2 pixel is a ring with no
		// node in it; it needs exactly one anchor at its first pixel in reading
		// order. Components that contain a node already have their nodes.
		inComp := map[image.Point]bool{}
		for _, p := range fg {
			if inComp[p] {
				continue
			}
			var comp []image.Point
			stack := []image.Point{p}
			inComp[p] = true
			hasNode := false
			for len(stack) > 0 {
				q := stack[len(stack)-1]
				stack = stack[:len(stack)-1]
				comp = append(comp, q)
				if deg[q] != 2 {
					hasNode = true
				}
				for _, s := range topologyStep {
					n := q.Add(s)
					if n.In(b) && !inComp[n] && m.Pix[n.Y*m.Stride+n.X] != 0 {
						inComp[n] = true
						stack = append(stack, n)
					}
				}
			}
			if hasNode {
				continue
			}
			first := comp[0]
			for _, q := range comp[1:] {
				if q.Y < first.Y || (q.Y == first.Y && q.X < first.X) {
					first = q
				}
			}
			want[first] = true
		}
		g, err := CenterlineGraph(m, TopologyOptions{})
		if err != nil {
			t.Fatal(err)
		}
		got := map[image.Point]bool{}
		for _, n := range g.Nodes {
			got[n.Point] = true
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("case %d: node set differs: got %v, want %v", i, got, want)
		}
	}
}
