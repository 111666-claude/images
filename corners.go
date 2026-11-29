package images

import (
	"fmt"
	"image"
	"math"
	"sort"

	"github.com/go-images/images/internal/kernels"
)

// Corner is one detected feature point: its image-relative integer coordinate
// and the Harris response strength there. Points returned by HarrisCorners are
// ordered by descending Response (ties broken by top-to-bottom, left-to-right
// scan order, so the result is deterministic).
type Corner struct {
	X, Y     int
	Response float64
}

// HarrisCorners runs the Harris & Stephens corner detector over img and returns
// the surviving corners sorted by descending response. Unlike an edge map (for
// example Sobel), which fires along an entire straight line, Harris responds
// only where the local structure tensor has two significant gradient
// directions — junctions, corners and high-curvature points — which makes it
// suitable for placing stable tracking control points on a texture.
//
// The pipeline mirrors skimage.feature.corner_harris (method="k") followed by
// corner_peaks:
//
//  1. the coverage-weighted Rec. 601 luminance is Gaussian-smoothed and Sobel
//     gradients are estimated;
//  2. the structure-tensor products (gx*gx, gx*gy, gy*gy) are smoothed by the
//     same Gaussian — sigma is the window scale of both smoothing stages, with
//     clamp-to-edge borders;
//  3. the response R = det(M) - k*trace(M)^2 is evaluated per pixel, k being
//     the sensitivity coefficient (skimage's default and the classic value is
//     0.05; smaller k detects more, sharper corners);
//  4. pixels with R > threshold and R > 0 are kept, then non-maximum
//     suppression removes adjacent duplicate peaks: scanning strongest first, a
//     candidate is rejected if an already accepted corner lies within
//     Chebyshev distance minDistance = max(1, round(sigma)) — i.e. within the
//     (2*minDistance+1)-square neighbourhood — so each local ridge yields one
//     corner.
//
// Because luminance is held on the [0,255] scale, R carries that scale squared
// and threshold is an absolute value on the same scale (a flat field gives R=0
// everywhere). The input is never modified and the coordinates are relative to
// the top-left of img's bounds (as with every other operation, a non-origin or
// non-RGBA image is first copied into an origin-anchored *image.RGBA).
//
// Transparent pixels are premultiplied by their alpha before the luminance is
// taken, so a fully transparent region contributes no gradient and cannot
// produce phantom corners. Single-row or single-column images degenerate to
// zero gradients under clamp-to-edge addressing and report no corners, as does
// a constant-colour image or one containing only a single straight edge. An
// image with empty Bounds returns an empty (non-nil) slice and no error.
//
// It returns an error if sigma is not positive, if k is not in (0, 0.25), or if
// threshold is negative.
func HarrisCorners(img image.Image, sigma, k, threshold float64) ([]Corner, error) {
	if sigma <= 0 {
		return nil, fmt.Errorf("images: harris corners: sigma must be positive, got %g", sigma)
	}
	if k <= 0 || k >= 0.25 {
		return nil, fmt.Errorf("images: harris corners: k must be in (0, 0.25), got %g", k)
	}
	if threshold < 0 {
		return nil, fmt.Errorf("images: harris corners: threshold must be non-negative, got %g", threshold)
	}
	src := ToRGBA(img)
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	if w == 0 || h == 0 {
		return []Corner{}, nil
	}
	resp := kernels.HarrisResponse(src.Pix, w, h, sigma, k)

	// Collect every positive, above-threshold response. R > 0 excludes flat
	// regions and straight edges, whose single-gradient-direction tensor gives a
	// non-positive response regardless of the chosen threshold.
	cands := make([]Corner, 0)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			r := resp[y*w+x]
			if r > threshold && r > 0 {
				cands = append(cands, Corner{X: x, Y: y, Response: r})
			}
		}
	}
	// Strongest first; raster order breaks ties so equal-response plateaus pick
	// a deterministic peak.
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].Response != cands[j].Response {
			return cands[i].Response > cands[j].Response
		}
		if cands[i].Y != cands[j].Y {
			return cands[i].Y < cands[j].Y
		}
		return cands[i].X < cands[j].X
	})

	// Greedy non-maximum suppression: accept a candidate only if no accepted
	// corner is within minDistance Chebyshev (a square exclusion window). With
	// minDistance == 1 this is the 3x3 local-maximum condition, which already
	// collapses the multi-pixel ridge around one corner into a single point.
	minDistance := int(math.Round(sigma))
	if minDistance < 1 {
		minDistance = 1
	}
	corners := make([]Corner, 0, len(cands))
	for _, c := range cands {
		blocked := false
		for _, keep := range corners {
			dx := c.X - keep.X
			if dx < 0 {
				dx = -dx
			}
			dy := c.Y - keep.Y
			if dy < 0 {
				dy = -dy
			}
			if dx <= minDistance && dy <= minDistance {
				blocked = true
				break
			}
		}
		if !blocked {
			corners = append(corners, c)
		}
	}
	return corners, nil
}
