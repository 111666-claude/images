// Copyright (c) 2026, the go-images authors
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

package ops

import (
	"errors"
	"fmt"
	"image"
)

// Connected-component labelling of a binary image: which foreground pixels
// belong together.
//
// # Method
//
// Run-based union-find. Every row is cut into runs of foreground pixels; a run
// is joined to the runs of the row above that touch it (a disjoint-set forest
// over run indices); one pass over the runs then folds each set into one
// component. Memory is proportional to the NUMBER OF RUNS, not to the number of
// pixels: a page of text is a few hundred thousand runs on a nine-megapixel
// scan, and no per-pixel label image is built.
//
// No paper was consulted for this file: the method is the textbook one and is
// checked against a plain flood fill (see TestComponentsMatchFloodFill and the
// fuzz target), not against a citation.
//
// # Bounds
//
// ⛔ THE INPUT IS UNTRUSTED. Three limits are enforced before the memory they
// protect is allocated or grown: [ComponentOptions.MaxPixels] on the image
// size, [ComponentOptions.MaxRuns] on the run table (an adversarial checkerboard
// has one run per two pixels, which is the worst case this algorithm has), and
// [ComponentOptions.MaxComponents] on the result.

// ErrComponentOptions reports a [ComponentOptions] that cannot be honoured.
var ErrComponentOptions = errors.New("ops: invalid component options")

// ErrComponentLimit reports an image that exceeds one of the bounds of
// [ComponentOptions]; nothing was labelled.
var ErrComponentLimit = errors.New("ops: component limit exceeded")

// Defaults of [ComponentOptions].
const (
	// DefaultComponentMaxPixels is 64 Mi pixels (67 megapixels).
	DefaultComponentMaxPixels = 1 << 26
	// DefaultComponentMaxRuns is 4 Mi runs, about 64 MiB of working memory.
	DefaultComponentMaxRuns = 1 << 22
	// DefaultComponentMaxComponents is 1 Mi components.
	DefaultComponentMaxComponents = 1 << 20
)

// ComponentOptions tunes [ConnectedComponents]. The zero value is usable and
// means the defaults named on each field.
type ComponentOptions struct {
	// Connectivity is 4 or 8. Zero means 8: two foreground pixels that touch
	// at a corner are one component, which is what ink on a page wants (a
	// diagonal stroke is one stroke).
	Connectivity int
	// MaxPixels refuses an image with more pixels than this. Zero means
	// [DefaultComponentMaxPixels].
	MaxPixels int
	// MaxRuns refuses an image that cuts into more runs than this. Zero means
	// [DefaultComponentMaxRuns].
	MaxRuns int
	// MaxComponents refuses an image with more components than this. Zero
	// means [DefaultComponentMaxComponents].
	MaxComponents int
}

// A Component is one connected set of foreground pixels.
type Component struct {
	// Bounds is the smallest rectangle holding every pixel of the component,
	// in the coordinates of the image (so it includes the image's Min).
	Bounds image.Rectangle
	// Area is the number of foreground pixels.
	Area int
	// Seed is the first pixel of the component in reading order (the leftmost
	// pixel of its topmost row), in the coordinates of the image. It is always a
	// foreground pixel OF THIS COMPONENT, which the corner of Bounds need not be:
	// a flood fill started at Seed visits exactly the component.
	Seed image.Point
}

// run is one horizontal stretch [x0, x1) of foreground on row y.
type run struct{ x0, x1, y int32 }

// ConnectedComponents labels the foreground of mask, where a pixel is
// foreground when its value is not zero, and returns the components in reading
// order of their first pixel (top to bottom, then left to right). An image with
// no foreground returns no components and no error.
//
// It returns [ErrComponentLimit] (wrapped) when the image is larger than
// opt.MaxPixels, cuts into more than opt.MaxRuns runs, or has more than
// opt.MaxComponents components, and [ErrComponentOptions] for a negative limit
// or a connectivity other than 4 or 8.
func ConnectedComponents(mask *image.Gray, opt ComponentOptions) ([]Component, error) {
	switch opt.Connectivity {
	case 0:
		opt.Connectivity = 8
	case 4, 8:
	default:
		return nil, fmt.Errorf("%w: connectivity %d, want 4 or 8", ErrComponentOptions, opt.Connectivity)
	}
	if opt.MaxPixels < 0 || opt.MaxRuns < 0 || opt.MaxComponents < 0 {
		return nil, fmt.Errorf("%w: negative limit in %+v", ErrComponentOptions, opt)
	}
	if opt.MaxPixels == 0 {
		opt.MaxPixels = DefaultComponentMaxPixels
	}
	if opt.MaxRuns == 0 {
		opt.MaxRuns = DefaultComponentMaxRuns
	}
	if opt.MaxComponents == 0 {
		opt.MaxComponents = DefaultComponentMaxComponents
	}
	if mask == nil {
		return nil, fmt.Errorf("%w: nil image", ErrComponentOptions)
	}
	b := mask.Bounds()
	w, h := b.Dx(), b.Dy()
	// An empty image has no row and no pixel: the loops below do nothing.
	if int64(w)*int64(h) > int64(opt.MaxPixels) {
		return nil, fmt.Errorf("%w: %dx%d pixels exceed %d", ErrComponentLimit, w, h, opt.MaxPixels)
	}
	// Coordinates are kept relative to Min in int32 (w and h are bounded by
	// MaxPixels only as a product, so a 1 x 2^26 image is possible: still int32).
	if w > 1<<30 || h > 1<<30 {
		return nil, fmt.Errorf("%w: %dx%d", ErrComponentLimit, w, h)
	}

	// Pass 1: cut the rows into runs and join each run to the touching runs of
	// the row above.
	var runs []run
	var parent []int32
	slack := int32(0) // 8-connectivity lets runs touch at a corner
	if opt.Connectivity == 8 {
		slack = 1
	}
	prevLo, prevHi := 0, 0 // runs[prevLo:prevHi] are the previous row's
	for y := 0; y < h; y++ {
		row := mask.Pix[y*mask.Stride : y*mask.Stride+w]
		curLo := len(runs)
		p := prevLo // two-pointer cursor into the previous row
		for x := 0; x < w; {
			if row[x] == 0 {
				x++
				continue
			}
			x0 := x
			for x < w && row[x] != 0 {
				x++
			}
			if len(runs) >= opt.MaxRuns {
				return nil, fmt.Errorf("%w: more than %d runs", ErrComponentLimit, opt.MaxRuns)
			}
			id := int32(len(runs))
			runs = append(runs, run{int32(x0), int32(x), int32(y)})
			parent = append(parent, id)
			// Previous-row runs that end before this one starts (with the
			// corner slack) cannot touch it or any later run of this row.
			for p < prevHi && runs[p].x1+slack <= int32(x0) {
				p++
			}
			for q := p; q < prevHi && runs[q].x0 < int32(x)+slack; q++ {
				union(parent, id, int32(q))
			}
		}
		prevLo, prevHi = curLo, len(runs)
	}

	// Pass 2: fold the runs of each set into one component.
	index := make([]int32, len(runs)) // root run -> component number + 1
	var comps []Component
	for i := range runs {
		r := runs[i]
		root := find(parent, int32(i))
		c := index[root]
		if c == 0 {
			if len(comps) >= opt.MaxComponents {
				return nil, fmt.Errorf("%w: more than %d components", ErrComponentLimit, opt.MaxComponents)
			}
			comps = append(comps, Component{Bounds: image.Rect(int(r.x0), int(r.y), int(r.x1), int(r.y)+1), Seed: image.Pt(int(r.x0), int(r.y))})
			c = int32(len(comps))
			index[root] = c
		}
		cp := &comps[c-1]
		cp.Area += int(r.x1 - r.x0)
		cp.Bounds.Min.X = min(cp.Bounds.Min.X, int(r.x0))
		cp.Bounds.Max.X = max(cp.Bounds.Max.X, int(r.x1))
		cp.Bounds.Max.Y = int(r.y) + 1
	}
	for i := range comps {
		comps[i].Bounds = comps[i].Bounds.Add(b.Min)
		comps[i].Seed = comps[i].Seed.Add(b.Min)
	}
	return comps, nil
}

// find returns the root of x, halving the path as it goes.
func find(parent []int32, x int32) int32 {
	for parent[x] != x {
		parent[x] = parent[parent[x]]
		x = parent[x]
	}
	return x
}

// union joins the sets of a and b, keeping the smaller index as the root so
// that components come out in reading order of their first run.
func union(parent []int32, a, b int32) {
	ra, rb := find(parent, a), find(parent, b)
	if ra < rb {
		parent[rb] = ra
	} else {
		parent[ra] = rb
	}
}
