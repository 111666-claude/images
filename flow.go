package images

import (
	"fmt"
	"image"
	"math"
)

// FlowVector is the result of tracking one point between two frames with
// OpticalFlow. DX and DY are the estimated displacement in pixels: when the
// tracked content was at p in the previous frame, it lies at (p.X+DX, p.Y+DY) in
// the next one. Confidence is in (0, 1] for a valid result: it rises with the
// strength of the local texture, which is what makes the motion observable, and
// falls with the photometric residual left once the displacement is applied.
//
// An invalid result (Valid false) reports no motion at all — DX and DY are 0 and
// Confidence is 0 — rather than a best-effort guess. Invalid means there is no
// reliable local motion to report: the window is low-texture or transparent, it
// does not fit wholly inside both frames, the frames are not origin-anchored, or
// the required displacement exceeds the caller's limit. Unlike a dense
// difference, which returns edge pairs for a translating texture, an invalid
// point says "not trackable here" instead of inventing a direction.
type FlowVector struct {
	DX         float64
	DY         float64
	Confidence float64
	Valid      bool
}

const (
	// flowMaxIter bounds the Gauss-Newton refinement. A well-textured point
	// converges in a handful of iterations; the cap only guards the pathological
	// case of a displacement that keeps oscillating instead of settling.
	flowMaxIter = 50
	// flowEpsilon is the step size (in pixels) below which the iteration is
	// considered converged.
	flowEpsilon = 1e-3
	// flowOpaqueTolerance is the slack under 1 alpha that bilinear interpolation
	// of opaque pixels may accumulate before being called non-opaque. A window
	// over opaque pixels samples to 1 to within floating-point error, while any
	// actually transparent pixel (even alpha 254, some 12% away) falls short by a
	// wide margin.
	flowOpaqueTolerance = 1e-6
	// flowMinEigen is the smallest acceptable eigenvalue of the window's
	// structure tensor, in mean-squared luminance-gradient units per pixel.
	// Luminance is normalised to [0, 1], so this rejects a flat patch while a
	// visible edge or corner clears it by orders of magnitude.
	flowMinEigen = 1e-4
	// flowEigenScale maps that eigenvalue onto the texture term of the
	// confidence: lambda/(lambda+scale). A point exactly at the validity
	// threshold scores 0.5 and stronger texture approaches 1.
	flowEigenScale = 1e-4
	// flowResidualScale is the RMS photometric residual (in luminance units,
	// where 1 is the full range) at which the fit term of the confidence halves.
	flowResidualScale = 0.02
)

// OpticalFlow estimates sparse local optical flow between two frames: for each
// given point it returns the sub-pixel displacement from prev to next, by
// Lucas-Kanade minimisation of the photometric difference over a square window
// of the local Rec. 601 luminance.
//
// This is the query for "how far did this small textured patch move?", the
// question a plain frame difference cannot answer: differencing two frames in
// which a texture has translated yields the two edges of the patch and nothing
// about the shift. The displacement is estimated from the luminance gradients of
// prev (central differences) and refined against prev's gradients warped onto
// bilinearly sampled luminance of next, so it is sub-pixel and involves no
// integer search.
//
// Both frames must have identical bounds, and radius must be at least 1; the
// window is the (2*radius+1) by (2*radius+1) square centred on the point.
// maxDisplacement, in pixels, bounds the displacement magnitude: 0 means no
// bound, and a solution that would leave that radius is reported invalid rather
// than clamped to a fabricated boundary value. A negative or NaN
// maxDisplacement is an error.
//
// The returned slice has the same length and order as points. A point yields an
// invalid FlowVector (Valid false, zero displacement, zero confidence) instead
// of a guess when:
//
//   - its window, including the one-pixel stencil the central-difference
//     gradients need, is not wholly inside both frames;
//   - the window is low-texture: its structure tensor's smallest eigenvalue is
//     below the tracking threshold (a flat or nearly flat patch constrains no
//     direction of motion);
//   - any pixel of the window is not fully opaque in either frame, so a cut-out
//     boundary cannot manufacture motion from the colour hidden under
//     transparency (or from the blended edge pixel itself);
//   - the frames' bounds are not origin-anchored. Point coordinates would be
//     ambiguous between the caller's space and the origin-anchored copy this
//     function reads, so convert with ToRGBA (and translate the points) first if
//     you want to track inside a sub-image. An empty frame is treated the same
//     way.
//
// OpticalFlow only reads the frames and never writes to either input: every
// operation in this package is a pure function. It returns an error for a nil
// frame, frames whose bounds differ, radius < 1, or a negative/NaN
// maxDisplacement.
func OpticalFlow(prev, next image.Image, points []image.Point, radius int, maxDisplacement float64) ([]FlowVector, error) {
	if prev == nil || next == nil {
		return nil, fmt.Errorf("images: optical flow: both frames must be non-nil")
	}
	if radius < 1 {
		return nil, fmt.Errorf("images: optical flow: radius must be positive, got %d", radius)
	}
	if math.IsNaN(maxDisplacement) || maxDisplacement < 0 {
		return nil, fmt.Errorf("images: optical flow: max displacement must be non-negative, got %g", maxDisplacement)
	}
	pb, nb := prev.Bounds(), next.Bounds()
	if pb != nb {
		return nil, fmt.Errorf("images: optical flow: frames must share bounds, got %v and %v", pb, nb)
	}
	out := make([]FlowVector, len(points))
	if pb.Empty() || pb.Min != (image.Point{}) {
		return out, nil
	}
	prevPlane := newFlowPlane(ToRGBA(prev))
	nextPlane := newFlowPlane(ToRGBA(next))
	for i, p := range points {
		out[i] = trackPoint(prevPlane, nextPlane, p, radius, maxDisplacement)
	}
	return out, nil
}

// flowPlane holds the per-pixel data a sparse flow query reads: the normalised
// Rec. 601 luminance, its central-difference gradients, and the alpha coverage.
// Gradients are defined only on the interior (x and y in [1, w-2]); a valid
// query window never reads outside that interior.
type flowPlane struct {
	lum   []float64
	gx    []float64
	gy    []float64
	alpha []float64
	w, h  int
}

func newFlowPlane(img *image.RGBA) flowPlane {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	n := w * h
	lum := make([]float64, n)
	alpha := make([]float64, n)
	for i := 0; i < n; i++ {
		j := i * 4
		lum[i] = (0.299*float64(img.Pix[j]) + 0.587*float64(img.Pix[j+1]) + 0.114*float64(img.Pix[j+2])) / 255
		alpha[i] = float64(img.Pix[j+3]) / 255
	}
	gx := make([]float64, n)
	gy := make([]float64, n)
	for y := 1; y < h-1; y++ {
		row := y * w
		for x := 1; x < w-1; x++ {
			i := row + x
			gx[i] = (lum[i+1] - lum[i-1]) / 2
			gy[i] = (lum[i+w] - lum[i-w]) / 2
		}
	}
	return flowPlane{lum: lum, gx: gx, gy: gy, alpha: alpha, w: w, h: h}
}

// trackPoint runs Lucas-Kanade on one point, returning an invalid FlowVector
// whenever the local evidence is insufficient. The structure tensor and the
// gradients come from prev; only next's luminance is resampled at the warped
// position. That asymmetry is deliberate — it gives the estimate a fixed,
// well-conditioned linearisation (recomputing the matrix each iteration can
// drift on a nearly flat patch) while still allowing sub-pixel motion.
func trackPoint(prev, next flowPlane, p image.Point, radius int, maxDisplacement float64) FlowVector {
	w, h := prev.w, prev.h
	// The window plus the one-pixel gradient stencil must lie inside the frame.
	if p.X-radius-1 < 0 || p.Y-radius-1 < 0 || p.X+radius+1 >= w || p.Y+radius+1 >= h {
		return FlowVector{}
	}
	// Every pixel of the window must be fully opaque. A window that straddles a
	// cut-out contains both the sprite and the transparent background, and the
	// visible boundary pins the patch in place while its interior moves — a
	// partial occlusion the local model cannot resolve, and a reliable source of
	// spurious motion from colour hidden under alpha 0. Treat it as untrackable.
	area := float64(2*radius+1) * float64(2*radius+1)
	var sxx, sxy, syy float64
	for y := p.Y - radius; y <= p.Y+radius; y++ {
		for x := p.X - radius; x <= p.X+radius; x++ {
			i := y*w + x
			if prev.alpha[i] < 1 {
				return FlowVector{}
			}
			ix, iy := prev.gx[i], prev.gy[i]
			sxx += ix * ix
			sxy += ix * iy
			syy += iy * iy
		}
	}
	// Shi-Tomasi conditioning: the smaller eigenvalue says how well the window
	// constrains motion in every direction. A flat (or edge-only) patch does not
	// constrain it completely, and cannot be tracked at all when it is flat.
	trace := sxx + syy
	lambdaMin := (trace - math.Sqrt((sxx-syy)*(sxx-syy)+4*sxy*sxy)) / 2
	lambdaMin /= area
	if lambdaMin < flowMinEigen {
		return FlowVector{}
	}
	det := sxx*syy - sxy*sxy
	// lambdaMin >= flowMinEigen > 0 implies det > 0, so the 2x2 solve below is
	// well defined.

	// Gauss-Newton on the displacement, starting at zero.
	dx, dy := 0.0, 0.0
	for iter := 0; iter < flowMaxIter; iter++ {
		var bx, by float64
		for y := p.Y - radius; y <= p.Y+radius; y++ {
			for x := p.X - radius; x <= p.X+radius; x++ {
				i := y*w + x
				diff := bilinear(next.lum, w, h, float64(x)+dx, float64(y)+dy) - prev.lum[i]
				bx += prev.gx[i] * diff
				by += prev.gy[i] * diff
			}
		}
		stepX := (syy*bx - sxy*by) / det
		stepY := (sxx*by - sxy*bx) / det
		dx -= stepX
		dy -= stepY
		// The whole shifted window must remain samplable. Callers reach here
		// with an in-frame displacement from the previous iteration (or zero), so
		// the sample positions are always in bounds.
		if !flowWindowInside(p, radius, dx, dy, w, h) {
			return FlowVector{}
		}
		if maxDisplacement > 0 && math.Hypot(dx, dy) > maxDisplacement+1e-9 {
			return FlowVector{}
		}
		if math.Hypot(stepX, stepY) < flowEpsilon {
			break
		}
	}

	// Score the fit: how much photometric error remains, and whether the
	// displaced window still lands wholly on opaque content in next (tracking
	// into the transparent background is not a motion observation either).
	var residual2 float64
	for y := p.Y - radius; y <= p.Y+radius; y++ {
		for x := p.X - radius; x <= p.X+radius; x++ {
			i := y*w + x
			nx, ny := float64(x)+dx, float64(y)+dy
			if bilinear(next.alpha, w, h, nx, ny) < 1-flowOpaqueTolerance {
				return FlowVector{}
			}
			diff := bilinear(next.lum, w, h, nx, ny) - prev.lum[i]
			residual2 += diff * diff
		}
	}
	rms := math.Sqrt(residual2 / area)
	texture := lambdaMin / (lambdaMin + flowEigenScale)
	fit := 1 / (1 + (rms/flowResidualScale)*(rms/flowResidualScale))
	return FlowVector{DX: dx, DY: dy, Confidence: texture * fit, Valid: true}
}

// flowWindowInside reports whether every pixel of the square window at p,
// displaced by (dx, dy), stays within the frame.
func flowWindowInside(p image.Point, radius int, dx, dy float64, w, h int) bool {
	return float64(p.X-radius)+dx >= 0 &&
		float64(p.X+radius)+dx <= float64(w-1) &&
		float64(p.Y-radius)+dy >= 0 &&
		float64(p.Y+radius)+dy <= float64(h-1)
}

// bilinear samples a plane at a position inside the frame (x in [0, w-1] and y
// in [0, h-1]). The right and bottom neighbours clamp, so a sample exactly on
// the last column or row is well defined.
func bilinear(p []float64, w, h int, x, y float64) float64 {
	x0, y0 := int(x), int(y)
	x1, y1 := min(x0+1, w-1), min(y0+1, h-1)
	fx, fy := x-float64(x0), y-float64(y0)
	top := p[y0*w+x0]*(1-fx) + p[y0*w+x1]*fx
	bottom := p[y1*w+x0]*(1-fx) + p[y1*w+x1]*fx
	return top*(1-fy) + bottom*fy
}
