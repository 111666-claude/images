// Copyright (c) 2026, the go-images authors
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

package ops

import (
	"errors"
	"fmt"
	"image"
	"sort"
)

// Centreline topology: a one-pixel-wide binary line read as a graph of
// endpoints, junctions and the pixel paths between them.
//
// A map editor thins a road mask down to single-pixel centrelines and then
// needs the structure back: where a road ends, where two roads meet, and which
// run of pixels is one editable segment. [CenterlineGraph] answers that from
// the mask alone.
//
// # Method
//
// Foreground is any pixel whose value is not zero. Two foreground pixels are
// adjacent when they share an EDGE — four-connectivity, deliberately, because
// the result is the four-neighbour graph the caller asked for. A diagonal step
// is therefore a break, not a connection: a stroke that moves only diagonally
// is a run of isolated pixels, not a path. A thinner that leaves diagonal steps
// must be run with a four-connected variant before this entry point, or the
// diagonal steps show up as isolated nodes.
//
// Every foreground pixel has a degree: how many of its four neighbours are
// foreground. A degree-2 pixel is the interior of a path and lies on exactly
// one edge. Every other degree is a node — degree 1 an endpoint, degree 3 or 4
// a junction (a fork), degree 0 an isolated pixel. An edge is traced from a
// node, through degree-2 pixels, to the next node. When the trace comes back to
// the node it started from, the edge is closed (Start == End).
//
// Each adjacency of the pixel graph is marked used at BOTH of its ends as the
// trace crosses it, so it belongs to exactly one edge: a pixel cannot be walked
// twice, no adjacency can be skipped, and an edge cannot be reported twice from
// its two ends.
//
// A connected component whose pixels are ALL of degree 2 is a ring with no
// node in it — a roundabout, a circular corridor. It is traced from the pixel
// that comes first in reading order (top to bottom, then left to right), which
// becomes a [NodeLoop] node of degree 2, and the trace comes back to it: the
// ring is one closed edge, not a lost component and not a set of loose
// fragments.
//
// # Stable numbering
//
// Node IDs are the reading order of the node pixels (top to bottom, then left
// to right). Edge IDs are the reading order of their start node, and within one
// start node the compass order north, east, south, west of the edge's first
// step. Two edges leaving the same node necessarily take different first steps,
// so that order is total. Running the same mask twice produces the same IDs,
// the same pixels and the same order.
//
// # Bounds
//
// ⛔ THE INPUT IS UNTRUSTED. [TopologyOptions.MaxPixels] bounds the working
// array (one byte per pixel holding the degree, the node flag and the four used
// bits), and MaxNodes and MaxEdges bound the result before it is allocated or
// grown. No per-pixel label image and no adjacency list are built: every
// foreground pixel is visited a constant number of times, and the output is
// proportional to the foreground it describes.

// ErrTopologyOptions reports a [TopologyOptions] that cannot be honoured.
var ErrTopologyOptions = errors.New("ops: invalid topology options")

// ErrTopologyLimit reports an image or a graph that exceeds one of the bounds
// of [TopologyOptions]; no graph was returned.
var ErrTopologyLimit = errors.New("ops: topology limit exceeded")

// Defaults of [TopologyOptions].
const (
	// DefaultTopologyMaxPixels is 64 Mi pixels, the same bound
	// [DefaultComponentMaxPixels] puts on a labelling: a topology graph is
	// built from the same kind of mask.
	DefaultTopologyMaxPixels = DefaultComponentMaxPixels
	// DefaultTopologyMaxNodes is 1 Mi nodes.
	DefaultTopologyMaxNodes = 1 << 20
	// DefaultTopologyMaxEdges is 1 Mi edges.
	DefaultTopologyMaxEdges = 1 << 20
)

// TopologyOptions tunes [CenterlineGraph]. The zero value is usable and means
// the defaults named on each field.
type TopologyOptions struct {
	// MaxPixels refuses an image with more pixels than this. Zero means
	// [DefaultTopologyMaxPixels].
	MaxPixels int
	// MaxNodes refuses a graph with more nodes than this. Zero means
	// [DefaultTopologyMaxNodes].
	MaxNodes int
	// MaxEdges refuses a graph with more edges than this. Zero means
	// [DefaultTopologyMaxEdges].
	MaxEdges int
}

// NodeKind says what a [TopologyNode] is. It is implied by the node's Degree,
// except that [NodeLoop] is a degree-2 pixel chosen as the anchor of a ring
// that has no endpoint or junction of its own.
type NodeKind int

const (
	// NodeEndpoint is a pixel of degree 1: the end of a path, including a path
	// that stops at the edge of the image.
	NodeEndpoint NodeKind = iota
	// NodeJunction is a pixel of degree 3 or 4: where paths meet or split.
	NodeJunction
	// NodeIsolated is a pixel of degree 0: a lone foreground pixel, or one that
	// touches only diagonally.
	NodeIsolated
	// NodeLoop is the degree-2 pixel from which a closed ring with no endpoint
	// or junction was traced. The ring is one closed [TopologyEdge] starting and
	// ending at this node.
	NodeLoop
)

// String names the kind for diagnostics and tests; an invalid value reports
// its integer form.
func (k NodeKind) String() string {
	switch k {
	case NodeEndpoint:
		return "endpoint"
	case NodeJunction:
		return "junction"
	case NodeIsolated:
		return "isolated"
	case NodeLoop:
		return "loop"
	default:
		return fmt.Sprintf("NodeKind(%d)", int(k))
	}
}

// A TopologyNode is one endpoint, junction, isolated pixel or loop anchor of a
// centreline.
type TopologyNode struct {
	// ID is the node's stable number, its index in [TopologyGraph.Nodes].
	ID int
	// Point is the pixel, in the coordinates of the input mask (so it includes
	// the mask's Bounds.Min).
	Point image.Point
	// Degree is how many of the pixel's four neighbours are foreground. It is
	// 0 for an isolated pixel, 2 for a loop anchor, and otherwise 1, 3 or 4.
	Degree int
	// Kind classifies the node; see [NodeKind].
	Kind NodeKind
}

// A TopologyEdge is one maximal run of degree-2 pixels between two nodes, in
// pixel order.
type TopologyEdge struct {
	// ID is the edge's stable number, its index in [TopologyGraph.Edges].
	ID int
	// Start and End are node IDs. They are equal for a closed edge (a ring),
	// including a ring traced from a [NodeLoop] anchor.
	Start, End int
	// Pixels is the edge's pixel sequence, from the Start node to the End node
	// inclusive. Consecutive pixels are four-neighbours, and no pixel of an
	// edge other than its two ends is a node. On a closed edge the first and
	// last points are the same pixel, and len(Pixels)-1 is the number of
	// adjacencies the ring contains.
	Pixels []image.Point
	// Closed reports whether the edge returns to its start node: it equals
	// Start == End.
	Closed bool
}

// A TopologyGraph is the four-neighbour topology of a binary centreline, as
// returned by [CenterlineGraph].
type TopologyGraph struct {
	// Nodes are every endpoint, junction, isolated pixel and loop anchor, in
	// reading order of their pixels.
	Nodes []TopologyNode
	// Edges are the paths between nodes, ordered by start node and then by the
	// first step's compass direction (north, east, south, west).
	Edges []TopologyEdge
}

// CenterlineGraph reads mask, where a pixel is foreground when its value is not
// zero, as a four-neighbour topology graph and returns its nodes and edges. An
// image with no foreground returns an empty graph and no error.
//
// The input is not modified. A pixel is a node when its four-neighbour degree
// is not 2, plus the reading-order-first pixel of a ring that consists only of
// degree-2 pixels; an edge is the run of degree-2 pixels between two nodes.
// Every four-neighbour adjacency of foreground pixels belongs to exactly one
// edge, a closed ring is one edge whose Start and End are its [NodeLoop] anchor,
// and an isolated pixel is a [NodeIsolated] node with no edge. See the comment
// at the top of topology.go for the numbering and for what four-connectivity
// means.
//
// It returns [ErrTopologyLimit] (wrapped) when the image is larger than
// opt.MaxPixels or the graph would have more than opt.MaxNodes nodes or more
// than opt.MaxEdges edges, and [ErrTopologyOptions] for a negative limit or a
// nil image.
func CenterlineGraph(mask *image.Gray, opt TopologyOptions) (*TopologyGraph, error) {
	if opt.MaxPixels < 0 || opt.MaxNodes < 0 || opt.MaxEdges < 0 {
		return nil, fmt.Errorf("%w: negative limit in %+v", ErrTopologyOptions, opt)
	}
	if opt.MaxPixels == 0 {
		opt.MaxPixels = DefaultTopologyMaxPixels
	}
	if opt.MaxNodes == 0 {
		opt.MaxNodes = DefaultTopologyMaxNodes
	}
	if opt.MaxEdges == 0 {
		opt.MaxEdges = DefaultTopologyMaxEdges
	}
	if mask == nil {
		return nil, fmt.Errorf("%w: nil image", ErrTopologyOptions)
	}
	b := mask.Bounds()
	w, h := b.Dx(), b.Dy()
	if w <= 0 || h <= 0 {
		return &TopologyGraph{}, nil
	}
	if int64(w)*int64(h) > int64(opt.MaxPixels) {
		return nil, fmt.Errorf("%w: %dx%d pixels exceed %d", ErrTopologyLimit, w, h, opt.MaxPixels)
	}
	// Coordinates are kept relative to Min in int (w and h are bounded by
	// MaxPixels only as a product, so a 1 x 2^26 image is possible).
	if w > 1<<30 || h > 1<<30 {
		return nil, fmt.Errorf("%w: %dx%d", ErrTopologyLimit, w, h)
	}

	// One byte per pixel: degree in the low three bits, the node flag in bit 3
	// and the four used-adjacency bits above it. A foreground byte can reach
	// 0xfc at most, so [topologyBackground] cannot be mistaken for one.
	st := make([]uint8, w*h)
	for i := range st {
		st[i] = topologyBackground
	}
	for y := 0; y < h; y++ {
		row := mask.Pix[y*mask.Stride : y*mask.Stride+w]
		base := y * w
		for x, v := range row {
			if v != 0 {
				st[base+x] = 0
			}
		}
	}
	for y := 0; y < h; y++ {
		base := y * w
		for x := 0; x < w; x++ {
			p := base + x
			if st[p] == topologyBackground {
				continue
			}
			if y > 0 && st[p-w] != topologyBackground {
				st[p]++
			}
			if y+1 < h && st[p+w] != topologyBackground {
				st[p]++
			}
			if x > 0 && st[p-1] != topologyBackground {
				st[p]++
			}
			if x+1 < w && st[p+1] != topologyBackground {
				st[p]++
			}
		}
	}

	// Every pixel whose degree is not 2 is a node, in reading order. A ring has
	// no such pixel; its anchor is chosen after the ordinary traces (below).
	nodes := make([]image.Point, 0)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			p := y*w + x
			if st[p] == topologyBackground || st[p]&topologyDegreeMask == 2 {
				continue
			}
			st[p] |= topologyNodeBit
			if len(nodes) >= opt.MaxNodes {
				return nil, fmt.Errorf("%w: more than %d nodes", ErrTopologyLimit, opt.MaxNodes)
			}
			nodes = append(nodes, image.Pt(x, y))
		}
	}

	// Trace one edge from (x, y) in direction d until the next node. Both ends
	// of every adjacency crossed are marked used, so no adjacency is traced
	// twice.
	raw := make([]rawTopologyEdge, 0)
	trace := func(x, y, d int) {
		path := []image.Point{image.Pt(x, y)}
		for {
			st[y*w+x] |= uint8(1) << uint(topologyUsedShift+d)
			nx, ny := x+topologyStep[d].X, y+topologyStep[d].Y
			st[ny*w+nx] |= uint8(1) << uint(topologyUsedShift+topologyBack[d])
			path = append(path, image.Pt(nx, ny))
			x, y = nx, ny
			if st[y*w+x]&topologyNodeBit != 0 {
				break
			}
			// A degree-2 pixel has exactly one neighbour other than the one the
			// trace arrived from; take it. The compass order makes the choice
			// stable, and the used bit on the way back makes it unique.
			back := topologyBack[d]
			for e := 0; e < 4; e++ {
				if e == back {
					continue
				}
				ex, ey := x+topologyStep[e].X, y+topologyStep[e].Y
				if ex < 0 || ey < 0 || ex >= w || ey >= h || st[ey*w+ex] == topologyBackground {
					continue
				}
				d = e
				break
			}
		}
		raw = append(raw, rawTopologyEdge{start: path[0], end: path[len(path)-1], dir: topologyDir(path[1], path[0]), path: path})
	}

	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			p := y*w + x
			if st[p]&topologyNodeBit == 0 {
				continue
			}
			for d := 0; d < 4; d++ {
				if st[p]&(uint8(1)<<uint(topologyUsedShift+d)) != 0 {
					continue
				}
				nx, ny := x+topologyStep[d].X, y+topologyStep[d].Y
				if nx < 0 || ny < 0 || nx >= w || ny >= h || st[ny*w+nx] == topologyBackground {
					continue
				}
				if len(raw) >= opt.MaxEdges {
					return nil, fmt.Errorf("%w: more than %d edges", ErrTopologyLimit, opt.MaxEdges)
				}
				trace(x, y, d)
			}
		}
	}

	// What is left untouched and still degree 2 is a component of degree-2
	// pixels only: a closed ring with no node. Anchor it at its first pixel in
	// reading order and trace it back to that anchor. The anchor is a node for
	// the trace and for the result, and the MaxNodes check below is the same
	// one the ordinary nodes passed.
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			p := y*w + x
			if st[p]&topologyDegreeMask != 2 || st[p]&topologyUsedBits != 0 {
				continue
			}
			if len(nodes) >= opt.MaxNodes {
				return nil, fmt.Errorf("%w: more than %d nodes", ErrTopologyLimit, opt.MaxNodes)
			}
			st[p] |= topologyNodeBit
			nodes = append(nodes, image.Pt(x, y))
			d := 0
			for ; d < 4; d++ {
				ex, ey := x+topologyStep[d].X, y+topologyStep[d].Y
				if ex >= 0 && ey >= 0 && ex < w && ey < h && st[ey*w+ex] != topologyBackground {
					break
				}
			}
			if len(raw) >= opt.MaxEdges {
				return nil, fmt.Errorf("%w: more than %d edges", ErrTopologyLimit, opt.MaxEdges)
			}
			trace(x, y, d)
		}
	}

	// Number the nodes in reading order. The list is already in that order for
	// the ordinary nodes and gains the ring anchors at the end, so sorting is a
	// no-op in the common case and total in every case.
	sort.Slice(nodes, func(i, j int) bool {
		if nodes[i].Y != nodes[j].Y {
			return nodes[i].Y < nodes[j].Y
		}
		return nodes[i].X < nodes[j].X
	})

	// Turn the traces into edges, then number them by start node and first
	// step. Two edges from one node take different first steps, so this order
	// is total and stable.
	type builtEdge struct {
		dir  int
		edge TopologyEdge
	}
	built := make([]builtEdge, len(raw))
	for i := range raw {
		r := &raw[i]
		pixels := make([]image.Point, len(r.path))
		for j, p := range r.path {
			pixels[j] = p.Add(b.Min)
		}
		built[i] = builtEdge{
			dir: r.dir,
			edge: TopologyEdge{
				Start:  nodeIndex(nodes, r.start),
				End:    nodeIndex(nodes, r.end),
				Pixels: pixels,
				Closed: r.start == r.end,
			},
		}
	}
	sort.Slice(built, func(i, j int) bool {
		a, c := &built[i], &built[j]
		if a.edge.Start != c.edge.Start {
			return a.edge.Start < c.edge.Start
		}
		return a.dir < c.dir
	})
	g := &TopologyGraph{
		Nodes: make([]TopologyNode, len(nodes)),
		Edges: make([]TopologyEdge, len(built)),
	}
	for i, p := range nodes {
		d := int(st[p.Y*w+p.X] & topologyDegreeMask)
		kind := NodeJunction
		switch d {
		case 0:
			kind = NodeIsolated
		case 1:
			kind = NodeEndpoint
		case 2:
			kind = NodeLoop
		}
		g.Nodes[i] = TopologyNode{ID: i, Point: p.Add(b.Min), Degree: d, Kind: kind}
	}
	for i := range built {
		built[i].edge.ID = i
		g.Edges[i] = built[i].edge
	}
	return g, nil
}

// Bits of the per-pixel state byte.
const (
	topologyDegreeMask uint8 = 0x07 // foreground degree, 0..4
	topologyNodeBit    uint8 = 0x08 // this pixel is a node
	topologyUsedShift        = 4    // used-adjacency bit for direction d
	topologyUsedBits   uint8 = 0xf0 // every used bit
)

// topologyBackground marks a pixel outside the foreground. Foreground degrees
// are 0..4 and a foreground byte can reach 0xfc, so 0xff is never one.
const topologyBackground uint8 = 0xff

// topologyStep is the compass order (north, east, south, west) used for every
// direction-dependent choice.
var topologyStep = [4]image.Point{{Y: -1}, {X: 1}, {Y: 1}, {X: -1}}

// topologyBack is the opposite direction: topologyBack[i] is the way back from
// the neighbour reached by step i.
var topologyBack = [4]int{2, 3, 0, 1}

// topologyDir returns the compass direction that steps from from to to, which
// are four-neighbours.
func topologyDir(to, from image.Point) int {
	switch {
	case to.Y < from.Y:
		return 0
	case to.X > from.X:
		return 1
	case to.Y > from.Y:
		return 2
	default:
		return 3
	}
}

// nodeIndex returns the ID of the node at p, which MUST be a node. nodes are
// sorted by row and then column, so the search finds the exact position: the
// first node not before p is p itself. The trace only ever records a node
// pixel, so there is no miss to report.
func nodeIndex(nodes []image.Point, p image.Point) int {
	return sort.Search(len(nodes), func(i int) bool {
		q := nodes[i]
		return q.Y > p.Y || (q.Y == p.Y && q.X >= p.X)
	})
}

// rawTopologyEdge is one trace before the nodes are numbered.
type rawTopologyEdge struct {
	start, end image.Point
	dir        int
	path       []image.Point
}
