package images

import (
	"fmt"
	"image"
	"math"
	"sort"
)

// Circle is a detected circle in the coordinate system of the edge image it was
// found in. Support is the number of edge pixels lying on its circumference
// (within a 1.5-pixel radial tolerance), the score the circles are ranked by.
type Circle struct {
	Center  image.Point
	Radius  int
	Support int
}

// HoughCircles finds circles of radii in [minRadius, maxRadius] in a binary
// edge image such as the output of Canny. It is a radius-limited Hough circle
// transform with gradient-direction guidance:
//
//  1. every edge pixel (Rec. 601 luma >= 128) whose local 5x5 neighbourhood has
//     a clear orientation casts its votes only along the inward and outward
//     edge normal instead of around a full ring — the local tangent is found by
//     a principal-axis (covariance) estimate over the neighbouring edge pixels,
//     which is exactly the tangent of a circle arc and stays meaningful on a
//     binary map where a raw Sobel gradient would read zero on the ridge. Edge
//     pixels with no oriented neighbourhood (isolated dots, very sparse arcs)
//     fall back to voting around the whole circumference;
//  2. a separate 2D centre accumulator is built for each radius and reduced with
//     plateau-aware non-maximum suppression, keeping peaks with at least
//     minVotes, so one circle cannot be reported once per neighbouring radius;
//  3. the peaks are merged in two stages — first a fixed centre/radius tolerance
//     across neighbouring radii, then a greedy support-score pass that absorbs
//     every candidate within half a kept circle's radius — to remove the
//     outward-vote ghosts the unknown normal sign creates and any discretisation
//     duplicates;
//  4. each survivor's support is counted directly from the edge pixels
//     (|distance-to-centre − radius| <= 1.5); candidates under a quarter of the
//     ideal circumference 2πr are rejected, and the circles are returned with
//     the highest support first, breaking ties by larger radius then reading
//     order of the centre.
//
// Circles whose centre would lie outside the image rectangle are not voted for;
// a partially visible or border-clipped circle with an in-image centre is still
// detected, with a correspondingly smaller support. The image's Bounds are
// honoured, including non-zero origins: returned centres use the input's
// coordinates. It returns an error if minRadius or maxRadius is below one, if
// maxRadius < minRadius, or if minVotes is below one. An image without edge
// pixels yields a nil slice and no error.
func HoughCircles(edges *image.RGBA, minRadius, maxRadius, minVotes int) ([]Circle, error) {
	if minRadius < 1 {
		return nil, fmt.Errorf("images: hough circles: minRadius must be >= 1, got %d", minRadius)
	}
	if maxRadius < minRadius {
		return nil, fmt.Errorf("images: hough circles: maxRadius %d must be >= minRadius %d", maxRadius, minRadius)
	}
	if minVotes < 1 {
		return nil, fmt.Errorf("images: hough circles: minVotes must be >= 1, got %d", minVotes)
	}
	if edges == nil {
		return nil, nil
	}
	b := edges.Bounds()
	w, h := b.Dx(), b.Dy()
	if w == 0 || h == 0 {
		return nil, nil
	}

	// Collect edge pixels as grid coordinates and keep a boolean lookup so the
	// local-neighbourhood orientation pass can test membership in O(1).
	isEdge := make([]bool, w*h)
	type edgePoint struct {
		x, y     int
		nx, ny   float64
		oriented bool
	}
	points := make([]edgePoint, 0, w*h/16)
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			i := edges.PixOffset(x, y)
			// Rec. 601 luma * 256; threshold 128 -> 32768.
			if 76*int(edges.Pix[i])+150*int(edges.Pix[i+1])+29*int(edges.Pix[i+2]) >= 32768 {
				gx, gy := x-b.Min.X, y-b.Min.Y
				isEdge[gy*w+gx] = true
				points = append(points, edgePoint{x: gx, y: gy})
			}
		}
	}
	if len(points) == 0 {
		return nil, nil
	}
	// The orientation depends only on the edge map, not on the radius, so it is
	// estimated once and shared by every accumulator.
	for i := range points {
		nx, ny, oriented := edgeNormal(isEdge, w, h, points[i].x, points[i].y)
		points[i].nx, points[i].ny, points[i].oriented = nx, ny, oriented
	}

	// A radius longer than the image diagonal cannot have an in-image centre, so
	// such radii can never win a vote; cap the sweep instead of rasterising and
	// scanning them pointlessly.
	diag := int(math.Hypot(float64(w), float64(h)))
	if maxRadius > diag {
		maxRadius = diag
	}
	if minRadius > maxRadius {
		return nil, nil
	}

	type candidate struct{ x, y, r, votes int }
	var candidates []candidate
	acc := make([]int, w*h)
	visited := make([]bool, w*h)
	for r := minRadius; r <= maxRadius; r++ {
		for i := range acc {
			acc[i] = 0
		}
		// Circle circumference in grid offsets, rasterised once per radius and
		// shared by every unoriented edge pixel.
		ring := circleRing(r)
		vote := func(x, y int) {
			if x >= 0 && x < w && y >= 0 && y < h {
				acc[y*w+x]++
			}
		}
		for _, p := range points {
			if !p.oriented {
				for _, o := range ring {
					vote(p.x+o.X, p.y+o.Y)
				}
				continue
			}
			// The normal sign is unknown (a ridge has no inside/outside), so
			// vote both ways along the radial line.
			ox := int(math.Round(float64(r) * p.nx))
			oy := int(math.Round(float64(r) * p.ny))
			vote(p.x+ox, p.y+oy)
			vote(p.x-ox, p.y-oy)
		}
		// Non-maximum suppression over the accumulator. Equal-vote bins form
		// plateaus (a radial line often rounds onto the same centre cell); the
		// whole plateau is suppressed except for its first (top-left) bin, so a
		// plateau never reports several adjacent centres and a plateau never
		// suppresses itself.
		for i := range visited {
			visited[i] = false
		}
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				idx := y*w + x
				if visited[idx] || acc[idx] < minVotes {
					continue
				}
				v := acc[idx]
				peak := true
				for dy := -1; dy <= 1 && peak; dy++ {
					ny := y + dy
					if ny < 0 || ny >= h {
						continue
					}
					for dx := -1; dx <= 1; dx++ {
						if dx == 0 && dy == 0 {
							continue
						}
						nx := x + dx
						if nx < 0 || nx >= w {
							continue
						}
						if acc[ny*w+nx] > v {
							peak = false
							break
						}
					}
				}
				if !peak {
					continue
				}
				// Flood the equal-valued plateau so only this bin survives.
				stack := []int{idx}
				visited[idx] = true
				for len(stack) > 0 {
					ci := stack[len(stack)-1]
					stack = stack[:len(stack)-1]
					cx, cy := ci%w, ci/w
					for dy := -1; dy <= 1; dy++ {
						ny := cy + dy
						if ny < 0 || ny >= h {
							continue
						}
						for dx := -1; dx <= 1; dx++ {
							if dx == 0 && dy == 0 {
								continue
							}
							nx := cx + dx
							if nx < 0 || nx >= w {
								continue
							}
							ni := ny*w + nx
							if !visited[ni] && acc[ni] == v {
								visited[ni] = true
								stack = append(stack, ni)
							}
						}
					}
				}
				candidates = append(candidates, candidate{x, y, r, v})
			}
		}
	}
	if len(candidates) == 0 {
		return nil, nil
	}
	// Highest-vote first; radius then reading order make the kept element
	// deterministic for equal scores.
	sort.Slice(candidates, func(i, j int) bool {
		a, c := candidates[i], candidates[j]
		if a.votes != c.votes {
			return a.votes > c.votes
		}
		if a.r != c.r {
			return a.r > c.r
		}
		if a.y != c.y {
			return a.y < c.y
		}
		return a.x < c.x
	})

	// Merge candidates that the centre/radius discretisation split: anything
	// within two pixels in centre and one pixel in radius of a kept circle is
	// the same physical circle (normal rounding can place duplicate peaks
	// just outside 8-connectivity).
	var kept []candidate
	for _, cand := range candidates {
		duplicate := false
		for _, k := range kept {
			if absInt(cand.x-k.x) <= 2 && absInt(cand.y-k.y) <= 2 && absInt(cand.r-k.r) <= 1 {
				duplicate = true
				break
			}
		}
		if !duplicate {
			kept = append(kept, cand)
		}
	}

	// Score every accumulator peak against the actual edge pixels: support is
	// the count of edge points on its circumference (within a 1.5-pixel radial
	// tolerance). A real circumference spans roughly 2πr pixels, so a peak under
	// a quarter of that — the unknown normal sign makes every oriented point
	// vote both ways, producing outward ghosts — is discarded outright.
	type scored struct {
		x, y, r, support int
	}
	var scoredCandidates []scored
	for _, k := range kept {
		support := 0
		for _, p := range points {
			dx, dy := float64(p.x-k.x), float64(p.y-k.y)
			if math.Abs(math.Hypot(dx, dy)-float64(k.r)) <= 1.5 {
				support++
			}
		}
		if support >= 3 && float64(support) >= 0.25*2*math.Pi*float64(k.r) {
			scoredCandidates = append(scoredCandidates, scored{k.x, k.y, k.r, support})
		}
	}
	// Greedy non-maximum suppression on the support score: take the strongest
	// circle, then absorb every remaining candidate whose centre is within half
	// its radius — discretisation duplicates and outward-vote ghosts cluster
	// tightly around the true centre, whereas genuinely separate circles are
	// further apart than either radius.
	sort.Slice(scoredCandidates, func(i, j int) bool {
		a, c := scoredCandidates[i], scoredCandidates[j]
		if a.support != c.support {
			return a.support > c.support
		}
		if a.r != c.r {
			return a.r > c.r
		}
		if a.y != c.y {
			return a.y < c.y
		}
		return a.x < c.x
	})
	circles := make([]Circle, 0, len(scoredCandidates))
	winners := make([]scored, 0, len(scoredCandidates))
	for _, cand := range scoredCandidates {
		duplicate := false
		for _, c := range winners {
			if math.Hypot(float64(cand.x-c.x), float64(cand.y-c.y)) <= 0.5*float64(c.r) {
				duplicate = true
				break
			}
		}
		if !duplicate {
			winners = append(winners, cand)
			circles = append(circles, Circle{
				Center:  image.Pt(cand.x+b.Min.X, cand.y+b.Min.Y),
				Radius:  cand.r,
				Support: cand.support,
			})
		}
	}
	sort.Slice(circles, func(i, j int) bool {
		a, c := circles[i], circles[j]
		if a.Support != c.Support {
			return a.Support > c.Support
		}
		if a.Radius != c.Radius {
			return a.Radius > c.Radius
		}
		if a.Center.Y != c.Center.Y {
			return a.Center.Y < c.Center.Y
		}
		return a.Center.X < c.Center.X
	})
	return circles, nil
}

// edgeNormal estimates the unit edge normal (nx, ny) at the edge pixel (x, y)
// from the edge pixels in its 5x5 neighbourhood. The principal axis of their
// covariance (relative to the neighbourhood centroid) is the local tangent, so
// its perpendicular is the radial direction for a circular contour; the wider
// window spans several points of the arc and keeps the estimate stable on a
// one-pixel ridge, where a raw Sobel gradient would read zero. It reports
// oriented=false when fewer than two neighbours exist or the distribution is
// isotropic (the two covariance eigenvalues are effectively equal), in which
// case no reliable direction exists.
func edgeNormal(isEdge []bool, w, h, x, y int) (nx, ny float64, oriented bool) {
	var sx, sy, sxx, syy, sxy float64
	n := 0.0
	for dy := -2; dy <= 2; dy++ {
		ny := y + dy
		if ny < 0 || ny >= h {
			continue
		}
		for dx := -2; dx <= 2; dx++ {
			nx := x + dx
			if nx < 0 || nx >= w || !isEdge[ny*w+nx] {
				continue
			}
			fx, fy := float64(dx), float64(dy)
			sx += fx
			sy += fy
			sxx += fx * fx
			syy += fy * fy
			sxy += fx * fy
			n++
		}
	}
	if n < 2 {
		return 0, 0, false
	}
	// Covariance of the neighbourhood offsets about their centroid.
	cxx := sxx - sx*sx/n
	cyy := syy - sy*sy/n
	cxy := sxy - sx*sy/n
	// Isotropic neighbourhood (e.g. a filled blob): no dominant axis.
	if math.Abs(cxx-cyy) < 1e-9 && math.Abs(cxy) < 1e-9 {
		return 0, 0, false
	}
	// Principal-axis angle: tan(2θ) = 2cxy / (cxx − cyy), θ being the tangent.
	theta := 0.5 * math.Atan2(2*cxy, cxx-cyy)
	tx, ty := math.Cos(theta), math.Sin(theta)
	// Rotate the tangent by 90° to get the normal; its sign is set by the
	// caller, which votes in both directions.
	return -ty, tx, true
}

// circleRing rasterises the circumference of a circle of radius r centred on
// the origin, using the midpoint algorithm with symmetric reflections, and
// returns the unique grid offsets it covers.
func circleRing(r int) []image.Point {
	seen := make(map[image.Point]struct{}, 8*r)
	ring := make([]image.Point, 0, 8*r)
	add := func(x, y int) {
		p := image.Pt(x, y)
		if _, ok := seen[p]; !ok {
			seen[p] = struct{}{}
			ring = append(ring, p)
		}
	}
	x, y, d := r, 0, 1-r
	for x >= y {
		add(x, y)
		add(y, x)
		add(-y, x)
		add(-x, y)
		add(-x, -y)
		add(-y, -x)
		add(y, -x)
		add(x, -y)
		y++
		if d < 0 {
			d += 2*y + 1
		} else {
			x--
			d += 2*(y-x) + 1
		}
	}
	return ring
}

// absInt returns the absolute value of x.
func absInt(x int) int {
	if x < 0 {
		return -x
	}
	return x
}
