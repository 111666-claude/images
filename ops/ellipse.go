// Copyright (c) 2026, the go-images authors
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

package ops

import (
	"errors"
	"fmt"
	"image"
	"math"
	"math/rand"
)

// Robust single-ellipse estimation from two-dimensional edge points.
//
// An instrument bezel, a gauge rim, a coin in a photo: the edge operators
// (Canny, Sobel, …) hand over a pile of pixels, and the question — where is
// the centre, how long are the axes, how far is it turned — is a fit, not a
// filter. [FitEllipse] answers it.
//
// # Method
//
// The base fit is Fitzgibbon's direct ellipse-specific least squares
// (Fitzgibbon, Pilu & Fisher, *Direct least square fitting of ellipses*,
// PAMI 21(5), 1999): the conic a x² + b xy + c y² + d x + e y + f = 0 is
// solved in one generalised eigensystem under the constraint 4ac − b² = 1,
// so every solution IS an ellipse — never a hyperbola that happens to pass
// near the points. Points are centred and scaled to unit RMS radius first;
// the raw monomial scatter matrix is hopeless conditioned otherwise.
//
// Robustness comes from a RANSAC loop around that fit: minimal samples are
// fitted, every point is scored by its Sampson distance to the candidate
// (the first-order approximation of the geometric distance to a conic,
// |F(p)| / |∇F(p)|), and the candidate with the most points within
// [EllipseOptions.InlierThreshold] wins. The winner is then polished by
// refitting on its own inliers, twice. A few outliers and a missing arc
// change nothing: they never outvote the rim.
//
// # Determinism
//
// The sampler is a fixed-seed PRNG and no map, clock or goroutine is
// involved: the same points in the same order always give the same ellipse.
//
// # Degenerate input
//
// Fewer than six points, a (near-)collinear set and bad options are errors,
// listed below. A near-circular ellipse is NOT an error: its axes are still
// meaningful, but its angle is not — the fit is returned with
// [Ellipse.AngleValid] false and Angle forced to 0. No path returns a NaN
// or an infinity.

// ErrEllipseOptions reports an [EllipseOptions] that cannot be honoured.
var ErrEllipseOptions = errors.New("ops: invalid ellipse options")

// ErrEllipsePoints reports a point set with too few points to fit an
// ellipse (fewer than six).
var ErrEllipsePoints = errors.New("ops: too few points for an ellipse")

// ErrEllipseCollinear reports a point set with no width: every point on (or
// negligibly far from) one line, so no bounded ellipse is determined. A set
// of identical points lands here too.
var ErrEllipseCollinear = errors.New("ops: points are collinear")

// ErrEllipseNoFit reports a point set no ellipse could be fitted to: no
// sampled subset produced an ellipse with the minimum of six supporters at
// the requested inlier threshold.
var ErrEllipseNoFit = errors.New("ops: no ellipse fits the points")

// Defaults of [EllipseOptions].
const (
	// DefaultEllipseInlierThreshold is a Sampson distance of two pixels.
	DefaultEllipseInlierThreshold = 2.0
	// DefaultEllipseIterations is 256 RANSAC trials.
	DefaultEllipseIterations = 256
)

// EllipseCircleRatio is the semi-axis ratio at and above which an ellipse is
// reported as near-circular: SemiMinor/SemiMajor >= EllipseCircleRatio makes
// [FitEllipse] clear [Ellipse.AngleValid] and zero the angle, because the
// orientation of a (near-)circle is noise, not measurement.
const EllipseCircleRatio = 0.98

// minEllipsePoints is how many points determine an ellipse fit, as a minimum
// for the input, a RANSAC sample and a usable inlier set.
const minEllipsePoints = 6

// ellipseSeed fixes the RANSAC sampler: the fit is a pure function of the
// input points.
const ellipseSeed = 0x5eed

// EllipseOptions tunes [FitEllipse]. The zero value is usable and means the
// defaults named on each field.
type EllipseOptions struct {
	// InlierThreshold is the Sampson distance, in pixels, within which a
	// point counts as supporting a candidate ellipse. Zero means
	// [DefaultEllipseInlierThreshold].
	InlierThreshold float64
	// Iterations is the number of RANSAC trials. Zero means
	// [DefaultEllipseIterations].
	Iterations int
}

// An Ellipse is the geometric result of [FitEllipse].
type Ellipse struct {
	// CenterX and CenterY are the centre of the ellipse, in the coordinates
	// of the input points.
	CenterX, CenterY float64
	// SemiMajor and SemiMinor are the semi-axis lengths, longest first:
	// SemiMajor >= SemiMinor always.
	SemiMajor, SemiMinor float64
	// Angle is the direction of the MAJOR axis in radians, measured from the
	// +x axis towards +y in the coordinate system of the points, normalised
	// to (-π/2, π/2]. It is 0 whenever AngleValid is false.
	Angle float64
	// AngleValid reports whether Angle means anything. An ellipse with
	// SemiMinor/SemiMajor >= [EllipseCircleRatio] is near-circular and its
	// orientation is undetermined: AngleValid is false and Angle is 0.
	AngleValid bool
}

// An EllipseFit is an [Ellipse] plus the evidence for it, aligned with the
// input point slice.
type EllipseFit struct {
	// Ellipse is the fitted ellipse.
	Ellipse Ellipse
	// Inliers marks the supporting points: Inliers[i] is true when point i
	// lies within the inlier threshold of the final ellipse.
	Inliers []bool
	// Residuals is the Sampson distance of every point to the final ellipse,
	// in pixels, whether the point supports the fit or not.
	Residuals []float64
	// Support is the number of inliers: how many points voted for this
	// ellipse.
	Support int
	// RMS is the root-mean-square Sampson residual over the inliers.
	RMS float64
}

// FitEllipse fits a single ellipse to two-dimensional edge points, robustly:
// a minority of outliers and local gaps in the arc are tolerated. The result
// is deterministic — the same points in the same order give the same fit.
//
// It returns [ErrEllipseOptions] (wrapped) for a negative or non-finite
// InlierThreshold or a negative Iterations, [ErrEllipsePoints] for fewer
// than six points, [ErrEllipseCollinear] for a set with no width, and
// [ErrEllipseNoFit] when no sampled ellipse gathers six supporters. A
// successful fit never contains a NaN or an infinity.
func FitEllipse(points []image.Point, opt EllipseOptions) (EllipseFit, error) {
	if opt.InlierThreshold < 0 || math.IsNaN(opt.InlierThreshold) || math.IsInf(opt.InlierThreshold, 0) {
		return EllipseFit{}, fmt.Errorf("%w: inlier threshold %g", ErrEllipseOptions, opt.InlierThreshold)
	}
	if opt.Iterations < 0 {
		return EllipseFit{}, fmt.Errorf("%w: iterations %d", ErrEllipseOptions, opt.Iterations)
	}
	if opt.InlierThreshold == 0 {
		opt.InlierThreshold = DefaultEllipseInlierThreshold
	}
	if opt.Iterations == 0 {
		opt.Iterations = DefaultEllipseIterations
	}
	if len(points) < minEllipsePoints {
		return EllipseFit{}, fmt.Errorf("%w: %d points, need at least %d", ErrEllipsePoints, len(points), minEllipsePoints)
	}
	if collinearPoints(points) {
		return EllipseFit{}, fmt.Errorf("%w: the set has no width", ErrEllipseCollinear)
	}

	// RANSAC: fit minimal samples, keep the conic with the most supporters.
	rng := rand.New(rand.NewSource(ellipseSeed))
	n := len(points)
	perm := make([]int, n)
	for i := range perm {
		perm[i] = i
	}
	var sample [minEllipsePoints]image.Point
	var best conic
	bestCount := -1
	for iter := 0; iter < opt.Iterations; iter++ {
		for i := 0; i < minEllipsePoints; i++ {
			j := i + rng.Intn(n-i)
			perm[i], perm[j] = perm[j], perm[i]
			sample[i] = points[perm[i]]
		}
		c, ok := fitConic(sample[:])
		if !ok {
			continue
		}
		count := 0
		for _, p := range points {
			if c.sampson(float64(p.X), float64(p.Y)) <= opt.InlierThreshold {
				count++
			}
		}
		if count > bestCount {
			bestCount = count
			best = c
		}
	}
	if bestCount < minEllipsePoints {
		return EllipseFit{}, fmt.Errorf("%w: no sample gathered %d supporters at threshold %g", ErrEllipseNoFit, minEllipsePoints, opt.InlierThreshold)
	}

	// Polish: refit on the winner's own inliers, twice, keeping a refinement
	// only while it still gathers the minimum support.
	inliers := make([]bool, n)
	for round := 0; round < 2; round++ {
		m := 0
		for i, p := range points {
			inliers[i] = best.sampson(float64(p.X), float64(p.Y)) <= opt.InlierThreshold
			if inliers[i] {
				m++
			}
		}
		if m < minEllipsePoints {
			break
		}
		sub := make([]image.Point, 0, m)
		for i, p := range points {
			if inliers[i] {
				sub = append(sub, p)
			}
		}
		if c, ok := fitConic(sub); ok {
			best = c
		}
	}

	// The final answer, with the evidence recomputed against it.
	e, ok := best.ellipse()
	if !ok {
		return EllipseFit{}, fmt.Errorf("%w: the winning conic is not a real ellipse", ErrEllipseNoFit)
	}
	fit := EllipseFit{Ellipse: e, Inliers: inliers, Residuals: make([]float64, n)}
	var ss float64
	for i, p := range points {
		r := best.sampson(float64(p.X), float64(p.Y))
		fit.Residuals[i] = r
		fit.Inliers[i] = r <= opt.InlierThreshold
		if fit.Inliers[i] {
			fit.Support++
			ss += r * r
		}
	}
	if fit.Support < minEllipsePoints {
		return EllipseFit{}, fmt.Errorf("%w: the refined ellipse kept only %d supporters", ErrEllipseNoFit, fit.Support)
	}
	fit.RMS = math.Sqrt(ss / float64(fit.Support))
	return fit, nil
}

// collinearPoints reports whether the points have no width: the smaller
// eigenvalue of their covariance is negligible next to the larger. A set of
// identical points counts as collinear.
func collinearPoints(pts []image.Point) bool {
	var mx, my float64
	for _, p := range pts {
		mx += float64(p.X)
		my += float64(p.Y)
	}
	nf := float64(len(pts))
	mx, my = mx/nf, my/nf
	var sxx, sxy, syy float64
	for _, p := range pts {
		dx, dy := float64(p.X)-mx, float64(p.Y)-my
		sxx += dx * dx
		sxy += dx * dy
		syy += dy * dy
	}
	tr := sxx + syy
	if tr == 0 {
		return true
	}
	disc := math.Sqrt(max(tr*tr-4*(sxx*syy-sxy*sxy), 0))
	return (tr-disc)/2 <= 1e-9*tr
}

// A conic is the implicit curve a x² + b xy + c y² + d x + e y + f = 0.
type conic struct{ a, b, c, d, e, f float64 }

// sampson returns the Sampson distance of (x, y) to the conic: |F| / |∇F|,
// the first-order approximation of the geometric distance. It is invariant
// to a rescaling of the coefficients. A point where the gradient vanishes
// (the centre) is infinitely far.
func (c conic) sampson(x, y float64) float64 {
	gx := 2*c.a*x + c.b*y + c.d
	gy := c.b*x + 2*c.c*y + c.e
	g := math.Hypot(gx, gy)
	if g == 0 {
		return math.Inf(1)
	}
	return math.Abs(c.a*x*x+c.b*x*y+c.c*y*y+c.d*x+c.e*y+c.f) / g
}

// ellipse converts the conic to geometric parameters, or reports that it is
// not a real ellipse (a hyperbola, an empty or a single-point locus).
func (c conic) ellipse() (Ellipse, bool) {
	a, b, cc, d, e, f := c.a, c.b, c.c, c.d, c.e, c.f
	if a < 0 { // the quadratic part must be positive definite
		a, b, cc, d, e, f = -a, -b, -cc, -d, -e, -f
	}
	det := 4*a*cc - b*b
	if det <= 0 || a <= 0 || cc <= 0 {
		return Ellipse{}, false
	}
	cx := (b*e - 2*cc*d) / det
	cy := (b*d - 2*a*e) / det
	fc := a*cx*cx + b*cx*cy + cc*cy*cy + d*cx + e*cy + f
	if fc >= 0 { // empty locus, or a single point
		return Ellipse{}, false
	}
	r := math.Hypot(a-cc, b)
	lMax := (a + cc + r) / 2 // eigenvalues of the quadratic part
	lMin := (a + cc - r) / 2
	if lMin <= 0 {
		return Ellipse{}, false
	}
	major := math.Sqrt(-fc / lMin)
	minor := math.Sqrt(-fc / lMax)
	// The major axis is the eigenvector for lMin; of the two closed forms,
	// use the longer vector (each degenerates on one axis-aligned case).
	v1x, v1y := b/2, lMin-a
	v2x, v2y := lMin-cc, b/2
	var ang float64
	if v1x*v1x+v1y*v1y >= v2x*v2x+v2y*v2y {
		ang = math.Atan2(v1y, v1x)
	} else {
		ang = math.Atan2(v2y, v2x)
	}
	// An axis has no arrow: the angle is defined modulo π, kept in (-π/2, π/2].
	for ang <= -math.Pi/2 {
		ang += math.Pi
	}
	for ang > math.Pi/2 {
		ang -= math.Pi
	}
	el := Ellipse{CenterX: cx, CenterY: cy, SemiMajor: major, SemiMinor: minor, Angle: ang, AngleValid: true}
	if minor >= EllipseCircleRatio*major {
		el.Angle, el.AngleValid = 0, false
	}
	if !el.finite() {
		return Ellipse{}, false
	}
	return el, true
}

// finite reports whether every number of the ellipse is finite.
func (e Ellipse) finite() bool {
	for _, v := range []float64{e.CenterX, e.CenterY, e.SemiMajor, e.SemiMinor, e.Angle} {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return false
		}
	}
	return true
}

// fitConic is Fitzgibbon's direct ellipse-specific least-squares fit: the
// conic minimising the sum of squared algebraic distances under the
// constraint 4ac − b² = 1, which admits ellipses only. ok is false when the
// points are (near-)collinear or no eigenvector satisfies the constraint.
func fitConic(pts []image.Point) (conic, bool) {
	// Normalise: centroid at the origin, unit RMS radius. The scatter matrix
	// of raw monomials x², xy, … is hopelessly conditioned otherwise.
	var mx, my float64
	for _, p := range pts {
		mx += float64(p.X)
		my += float64(p.Y)
	}
	nf := float64(len(pts))
	mx, my = mx/nf, my/nf
	var sc float64
	for _, p := range pts {
		dx, dy := float64(p.X)-mx, float64(p.Y)-my
		sc += dx*dx + dy*dy
	}
	sc = math.Sqrt(sc / nf)
	if sc == 0 {
		return conic{}, false
	}

	// Scatter matrix S = DᵀD for design rows [q | l] with the quadratic part
	// q = (u², uv, v²) and the linear part l = (u, v, 1), in normalised
	// coordinates u = (x−mx)/sc, v = (y−my)/sc.
	var s1 [3][3]float64 // Σ q qᵀ
	var s2 [3][3]float64 // Σ q lᵀ
	var s3 [3][3]float64 // Σ l lᵀ
	for _, p := range pts {
		u := (float64(p.X) - mx) / sc
		v := (float64(p.Y) - my) / sc
		q := [3]float64{u * u, u * v, v * v}
		l := [3]float64{u, v, 1}
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ {
				s1[i][j] += q[i] * q[j]
				s2[i][j] += q[i] * l[j]
				s3[i][j] += l[i] * l[j]
			}
		}
	}
	s3inv, ok := invSym3(s3)
	if !ok {
		return conic{}, false // the sample itself is collinear
	}

	// Eliminate the linear part: the quadratic coefficients a1 solve the
	// generalised eigensystem M a1 = λ C1 a1 with M the Schur complement
	// S1 − S2 S3⁻¹ S2ᵀ and C1 the constraint matrix of 4ac − b² = 1.
	var g, m [3][3]float64
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			for k := 0; k < 3; k++ {
				g[i][j] += s2[i][k] * s3inv[k][j]
			}
		}
	}
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			m[i][j] = s1[i][j]
			for k := 0; k < 3; k++ {
				m[i][j] -= g[i][k] * s2[j][k]
			}
		}
	}
	for i := 0; i < 3; i++ { // symmetrise away the rounding
		for j := i + 1; j < 3; j++ {
			avg := (m[i][j] + m[j][i]) / 2
			m[i][j], m[j][i] = avg, avg
		}
	}
	// T = C1⁻¹ M with C1⁻¹ = [[0,0,½],[0,−1,0],[½,0,0]].
	t := [3][3]float64{
		{m[2][0] / 2, m[2][1] / 2, m[2][2] / 2},
		{-m[1][0], -m[1][1], -m[1][2]},
		{m[0][0] / 2, m[0][1] / 2, m[0][2] / 2},
	}

	// Exactly one eigenvector of T satisfies the ellipse constraint
	// (Fitzgibbon 1999); take the valid one with the smallest cost.
	var a1 [3]float64
	bestCost := math.Inf(1)
	found := false
	for _, lambda := range cubicRoots(t) {
		u, ok := nullVec(t, lambda)
		if !ok {
			continue
		}
		k := 4*u[0]*u[2] - u[1]*u[1] // uᵀ C1 u
		if k <= 0 {
			continue
		}
		if lambda < bestCost {
			bestCost = lambda
			found = true
			s := math.Sqrt(k)
			a1 = [3]float64{u[0] / s, u[1] / s, u[2] / s}
		}
	}
	if !found {
		return conic{}, false
	}

	// The linear part follows: a2 = −S3⁻¹ S2ᵀ a1.
	var w [3]float64
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			w[i] += s2[j][i] * a1[j]
		}
	}
	var a2 [3]float64
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			a2[i] -= s3inv[i][j] * w[j]
		}
	}

	// Back to the original coordinates: substitute u = (x−mx)/sc,
	// v = (y−my)/sc and multiply through by sc².
	a, b, c := a1[0], a1[1], a1[2]
	d, e, f := a2[0], a2[1], a2[2]
	return conic{
		a: a,
		b: b,
		c: c,
		d: sc*d - 2*a*mx - b*my,
		e: sc*e - 2*c*my - b*mx,
		f: a*mx*mx + b*mx*my + c*my*my - sc*(d*mx+e*my) + f*sc*sc,
	}, true
}

// invSym3 inverts a symmetric 3×3 matrix, reporting singularity (relative to
// the matrix scale, so a near-collinear scatter block counts as singular).
func invSym3(m [3][3]float64) ([3][3]float64, bool) {
	a, b, c := m[0][0], m[0][1], m[0][2]
	d, e := m[1][1], m[1][2]
	f := m[2][2]
	A := d*f - e*e
	B := c*e - b*f
	C := b*e - c*d
	D := a*f - c*c
	E := b*c - a*e
	F := a*d - b*b
	det := a*A + b*B + c*C
	s := math.Abs(a) + math.Abs(d) + math.Abs(f)
	if s == 0 || math.Abs(det) <= 1e-12*s*s*s {
		return [3][3]float64{}, false
	}
	return [3][3]float64{
		{A / det, B / det, C / det},
		{B / det, D / det, E / det},
		{C / det, E / det, F / det},
	}, true
}

// cubicRoots returns the real roots of the characteristic polynomial of t,
// det(λI − t) = 0. The matrix comes from a generalised symmetric problem, so
// its eigenvalues are real; rounding may still hide a pair, and then only
// the real roots come back.
func cubicRoots(t [3][3]float64) []float64 {
	t1 := t[0][0] + t[1][1] + t[2][2]
	t2 := t[0][0]*t[1][1] - t[0][1]*t[1][0] +
		t[0][0]*t[2][2] - t[0][2]*t[2][0] +
		t[1][1]*t[2][2] - t[1][2]*t[2][1]
	t3 := t[0][0]*(t[1][1]*t[2][2]-t[1][2]*t[2][1]) -
		t[0][1]*(t[1][0]*t[2][2]-t[1][2]*t[2][0]) +
		t[0][2]*(t[1][0]*t[2][1]-t[1][1]*t[2][0])
	// λ³ − t1 λ² + t2 λ − t3 = 0; depress with λ = μ + t1/3 into μ³ + pμ + q.
	p := t2 - t1*t1/3
	q := -2*t1*t1*t1/27 + t1*t2/3 - t3
	off := t1 / 3
	disc := q*q/4 + p*p*p/27
	if disc > 0 {
		s := math.Sqrt(disc)
		return []float64{math.Cbrt(-q/2+s) + math.Cbrt(-q/2-s) + off}
	}
	r := math.Sqrt(-p / 3)
	if r == 0 {
		return []float64{off}
	}
	phi := math.Acos(min(max(-q/(2*r*r*r), -1), 1))
	roots := make([]float64, 0, 3)
	for k := 0; k < 3; k++ {
		roots = append(roots, 2*r*math.Cos((phi-2*math.Pi*float64(k))/3)+off)
	}
	return roots
}

// nullVec returns a unit vector in the null space of t − λI: the largest
// cross product of a pair of its rows. ok is false when every pair is
// negligible, i.e. the matrix has nullity above one.
func nullVec(t [3][3]float64, lambda float64) ([3]float64, bool) {
	var n [3][3]float64
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			n[i][j] = t[i][j]
		}
		n[i][i] -= lambda
	}
	cross := func(a, b [3]float64) [3]float64 {
		return [3]float64{a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]}
	}
	best := cross(n[0], n[1])
	bestNorm := dot3(best, best)
	for _, c := range [][3]float64{cross(n[0], n[2]), cross(n[1], n[2])} {
		if nn := dot3(c, c); nn > bestNorm {
			best, bestNorm = c, nn
		}
	}
	var scale float64
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			scale = max(scale, math.Abs(t[i][j]))
		}
	}
	if scale == 0 || bestNorm <= 1e-24*scale*scale*scale*scale {
		return [3]float64{}, false
	}
	s := math.Sqrt(bestNorm)
	return [3]float64{best[0] / s, best[1] / s, best[2] / s}, true
}

func dot3(a, b [3]float64) float64 { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }
