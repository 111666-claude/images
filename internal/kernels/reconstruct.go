package kernels

// Grayscale morphological reconstruction by dilation (geodesic dilation to
// stability), the building block behind opening-by-reconstruction, hole filling
// and basin/connected-marker extraction. The classic reference is Vincent,
// "Morphological Grayscale Reconstruction in Image Analysis" (1993); this is the
// two-raster-scan hybrid with a FIFO queue for the residual propagation, the
// same scheme scikit-image's reconstruction() uses.
//
// Reconstruction is inherently an ordered, data-dependent flood, so unlike the
// separable morphology kernels it is serial. Memory is strictly linear in the
// pixel count: one working copy of the channel plus two fixed index arrays
// (queue links, in-queue flags). No iteration limit exists — the flood runs
// until idempotence, so an arbitrarily long thin corridor is never truncated —
// and intermediate images are never retained.

// ReconstructDilate computes, per colour channel, the grayscale morphological
// reconstruction by dilation of marker under mask and writes it into dst.
//
// Starting from marker, each pixel is repeatedly raised to the largest value
// reachable by geodesic dilation over the chosen adjacency (eight neighbours
// when eight is true, four otherwise), never above the mask value at the
// target pixel; iteration stops at the fixed point. Marker values above the
// mask are clipped to the mask first, so every output byte satisfies
// marker <= result <= mask component-wise. dst, marker and mask are RGBA
// slices of width*height pixels with identical length; the alpha byte is
// copied from the mask unchanged, matching Erode/Dilate. The three colour
// channels are independent reconstructions sharing one scratch allocation.
func ReconstructDilate(dst, marker, mask []uint8, width, height int, eight bool) {
	n := width * height
	if n == 0 {
		return
	}
	st := newReconstructState(n, width, height, eight)
	for c := 0; c < 3; c++ {
		st.run(dst, marker, mask, c)
	}
	for i := 0; i < n; i++ {
		dst[i*4+3] = mask[i*4+3]
	}
}

// reconstructState holds the per-channel-independent working storage of a
// reconstruction, reused across the three colour channels so a whole image
// costs a single set of allocations. cur is the evolving marker (the only
// image retained); links is the intrusive FIFO queue (a singly linked list
// threaded through pixel indices, -1 the null link); inQ marks pixels already
// sitting in the queue so re-enqueueing can never fork the list. Neighbours
// are the fixed cross/square offsets checked against the frame, so no
// per-pixel adjacency table is stored. All arrays have length n, hence total
// storage stays O(n) regardless of corridor length or how often a pixel
// changes value during the flood.
type reconstructState struct {
	n     int
	w     int
	h     int
	eight bool
	cur   []int32
	links []int32
	inQ   []bool
}

// newReconstructState allocates the linear working storage for an n-pixel
// flood. The image boundary convention is the same one a flood fill uses:
// propagation stops at the rectangle frame, never wraps an edge and invents
// no virtual clamped neighbour.
func newReconstructState(n, width, height int, eight bool) *reconstructState {
	return &reconstructState{
		n:     n,
		w:     width,
		h:     height,
		eight: eight,
		cur:   make([]int32, n),
		links: make([]int32, n),
		inQ:   make([]bool, n),
	}
}

// forEachNeighbor calls fn(q) for every in-bounds neighbour of p under the
// chosen adjacency. The cross (4-mode) offsets are always visited first.
func (st *reconstructState) forEachNeighbor(p int, fn func(q int)) {
	x, y := p%st.w, p/st.w
	if x > 0 {
		fn(p - 1) // west
	}
	if x+1 < st.w {
		fn(p + 1) // east
	}
	if y > 0 {
		fn(p - st.w) // north
	}
	if y+1 < st.h {
		fn(p + st.w) // south
	}
	if st.eight {
		if y > 0 {
			row := p - st.w
			if x > 0 {
				fn(row - 1) // north-west
			}
			if x+1 < st.w {
				fn(row + 1) // north-east
			}
		}
		if y+1 < st.h {
			row := p + st.w
			if x > 0 {
				fn(row - 1) // south-west
			}
			if x+1 < st.w {
				fn(row + 1) // south-east
			}
		}
	}
}

// run reconstructs one channel (c in 0..2 selects R/G/B) into dst. It first
// clips the marker to the mask (a marker above the mask would lie outside the
// geodesic space), then drives the two-scan hybrid:
//
//  1. Forward raster scan (top-left to bottom-right). Each pixel takes the
//     maximum of itself and its already-scanned predecessors, capped by the
//     mask, so values spread down and right in one pass.
//  2. Backward raster scan (bottom-right to top-left) over the successors,
//     which closes the up/left gap a single forward pass cannot reach (most
//     visibly the diagonal adjacency in 8-mode).
//  3. FIFO propagation. Every pixel still capable of raising a neighbour is
//     queued during the scans; the drain phase raises neighbours (mask-capped)
//     and enqueues each changed neighbour until the queue empties. Drainage is
//     the stability test — there is no fixed iteration count, so the result is
//     the exact least fixed point independent of corridor length.
func (st *reconstructState) run(dst, marker, mask []uint8, c int) {
	n, w := st.n, st.w
	for p := 0; p < n; p++ {
		v := int32(marker[p*4+c])
		if m := int32(mask[p*4+c]); v > m {
			v = m
		}
		st.cur[p] = v
		st.links[p] = -1
		st.inQ[p] = false
	}

	head, tail := int32(-1), int32(-1)
	enqueue := func(p int) {
		if st.inQ[p] {
			return
		}
		st.inQ[p] = true
		st.links[p] = -1
		if tail < 0 {
			head, tail = int32(p), int32(p)
			return
		}
		st.links[tail] = int32(p)
		tail = int32(p)
	}
	dequeue := func() int {
		p := int(head)
		head = st.links[head]
		if head < 0 {
			tail = -1
		}
		st.inQ[p] = false
		return p
	}
	// canRaiseNeighbor reports whether p can still lift at least one
	// neighbour. The pixel's own mask is deliberately NOT a stop condition:
	// sitting at its mask only means p itself cannot rise, but its value can
	// still lift a neighbour whose mask is higher. The mask ceiling is
	// applied per target during the drain instead.
	canRaiseNeighbor := func(p int, v int32) bool {
		can := false
		st.forEachNeighbor(p, func(q int) {
			if st.cur[q] < v {
				can = true
			}
		})
		return can
	}

	// Phase 1: forward scan. The predecessors already visited in raster order
	// are west, north-west/north-east (diagonals only in 8-mode) and north.
	for y := 0; y < st.h; y++ {
		for x := 0; x < w; x++ {
			p := y*w + x
			v := st.cur[p]
			if x > 0 {
				if q := st.cur[p-1]; q > v {
					v = q
				}
			}
			if y > 0 {
				row := p - w
				if st.eight && x > 0 {
					if q := st.cur[row-1]; q > v {
						v = q
					}
				}
				if q := st.cur[row]; q > v {
					v = q
				}
				if st.eight && x+1 < w {
					if q := st.cur[row+1]; q > v {
						v = q
					}
				}
			}
			if m := int32(mask[p*4+c]); v > m {
				v = m
			}
			st.cur[p] = v
			if canRaiseNeighbor(p, v) {
				enqueue(p)
			}
		}
	}

	// Phase 2: backward scan over the east/south (and south-diagonal)
	// successors, again queuing pixels with residual propagation potential.
	for y := st.h - 1; y >= 0; y-- {
		for x := w - 1; x >= 0; x-- {
			p := y*w + x
			v := st.cur[p]
			if x+1 < w {
				if q := st.cur[p+1]; q > v {
					v = q
				}
			}
			if y+1 < st.h {
				row := p + w
				if st.eight && x+1 < w {
					if q := st.cur[row+1]; q > v {
						v = q
					}
				}
				if q := st.cur[row]; q > v {
					v = q
				}
				if st.eight && x > 0 {
					if q := st.cur[row-1]; q > v {
						v = q
					}
				}
			}
			if m := int32(mask[p*4+c]); v > m {
				v = m
			}
			st.cur[p] = v
			if canRaiseNeighbor(p, v) {
				enqueue(p)
			}
		}
	}

	// Phase 3: drain. A dequeued pixel raises every lower neighbour up to its
	// own value or the neighbour's mask, whichever binds first, and queues the
	// neighbour for further spreading. Values only rise, so a stale entry
	// (the pixel was raised again while queued) simply propagates the newer,
	// higher value — never an error.
	for head >= 0 {
		p := dequeue()
		v := st.cur[p]
		st.forEachNeighbor(p, func(q int) {
			if st.cur[q] >= v {
				return
			}
			nv := v
			if m := int32(mask[q*4+c]); nv > m {
				nv = m
			}
			if nv > st.cur[q] {
				st.cur[q] = nv
				enqueue(q)
			}
		})
	}

	for p := 0; p < n; p++ {
		dst[p*4+c] = uint8(st.cur[p])
	}
}
