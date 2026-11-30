// Copyright (c) 2026, the go-images authors
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

package ops

import (
	"errors"
	"fmt"
	"image"

	"github.com/go-images/images/internal/kernels"
)

// Local texture: what the neighbourhood around a pixel looks like, as opposed
// to how bright it is.
//
// # Why not an edge map
//
// An edge operator ([Sobel], [Laplacian], [Canny]) answers "how fast is the
// luminance changing here". A brick wall, a field of grass and a painted wall
// can share an average brightness and even an edge energy, and the edge map
// cannot say which is which: a shadow line and a course of mortar are both one
// bright line. What separates them is the SHAPE of the neighbourhood — how many
// of the pixels around a point sit above it, and in what arrangement. The local
// binary pattern (LBP) records exactly that, and [LocalBinaryPatternHistogram]
// turns a region's pattern map into a ten-bin signature that can be compared
// across regions, so a material library can tell a wall from a lawn from a
// flat patch of paint even where their edge maps agree.
//
// Ojala, Pietikäinen and Mäenpää, "Multiresolution gray-scale and rotation
// invariant texture classification with local binary patterns", IEEE TPAMI
// 24(7), 971–987, 2002: sample eight points around each pixel, set a bit where
// a sample is at least as bright as the centre, and read the eight bits as a
// ring. The "uniform" variant keeps only the rings with at most two circular
// 0/1 transitions — flat patches, edges and corners, the shapes that occur on
// real surfaces — as distinct codes and merges every irregular ring into one.
// Because rotating the ring changes neither its transition count nor its run
// length, the code is rotation invariant: the same physical texture gives the
// same code whichever way the camera was held. That invariance is the point:
// the histogram of a region depends on its material, not on its orientation.
//
// # The eight-sample form
//
// This implementation fixes the eight samples at the compass points and
// diagonals of a square ring of the given radius. At radius 1 that is exactly
// the original LBP_8,1 operator of the paper — the eight pixels of the 3x3
// neighbourhood — and radius 2, 3, … take the same eight directions from the
// compass points and diagonals of the 5x5, 7x7, … window. Eight samples give
// ten codes 0..9 that fit one byte per pixel and one ten-bin histogram, where a
// general P would make both the code range and the histogram length depend on
// P. The radius is the scale: 1 looks at the immediate neighbours, a larger
// radius reaches across a brick or a tuft of grass, at the same cost — eight
// comparisons per pixel whatever the radius.
//
// The code mapping is scikit-image's method="uniform" at P = 8: a ring with at
// most two circular transitions gets the code scikit-image gives it (0, 8, or
// the run length 1..7), every other ring gets 9, exactly as scikit-image maps
// it to 9. The SAMPLING is not the circular one scikit-image defaults to: it
// bilinearly samples a circle (diagonals at 0.707 pixels for radius 1) where
// this operator reads whole pixels, so the two can classify a fine texture
// differently — see below — and on such an image the ten codes are the same
// alphabet but the maps differ.
//
// ⛔ THE SAMPLES ARE WHOLE PIXELS ON A SQUARE RING, NOT A CIRCLE. A circle of
// radius 1 places its diagonal samples 0.707 pixels away and bilinear-samples
// there, which blends the centre pixel into its own diagonal taps: a
// black/white checkerboard then gives every pixel eight samples of about
// (centre + neighbour)/2, all brighter than a black centre, and the highest-
// frequency texture there is reads as the flat class. The square ring compares
// actual diagonal neighbours, so the checkerboard is visibly textured (class
// 9). The footprint is therefore slightly anisotropic at radius > 1; the CODE
// is still rotation invariant, the sampling is not claimed to be.
//
// # Bounds and transparency
//
// The input may be any image.Image; it is converted with [ToRGBA], so a
// sub-image or a non-origin source reads at its own coordinates and the result
// is anchored at the origin with the same dimensions. Transparent pixels are
// NOT skipped and are not treated as background: the luminance is computed
// from their R, G and B exactly as [Sobel] and the rest of the package do. A
// caller for whom alpha means "no data" should mask the pattern map itself.
// A nil image is an error ([ErrLocalBinaryPattern]); an image with no pixels
// is not, and its empty map has an empty histogram.

// ErrLocalBinaryPattern reports a nil image or parameters that the operator
// cannot be carried out with. It is returned wrapped, with the offending value
// named.
var ErrLocalBinaryPattern = errors.New("ops: invalid local binary pattern parameters")

// LocalBinaryPattern returns the rotation-invariant uniform local binary
// pattern map of img: an *image.Gray of the same dimensions as img, anchored at
// the origin, one byte per pixel. The byte is one of ten texture classes:
//
//	0    every one of the eight neighbours is darker than the centre
//	1    a single brighter neighbour — an isolated edge or a speck
//	2-7  a circular run of that many brighter neighbours — a step edge (4),
//	     a corner (3, 5), a shallow ridge (2, 6) or a thin line (1, 7)
//	8    every neighbour is at least as bright as the centre — a flat patch,
//	     or the dark side of a ridge
//	9    irregular: more than two 0/1 transitions, i.e. noise or fine texture
//
// The comparison is "at least", so a constant region is all 8s (every sample
// equals the centre), not all 0s: LBP measures shape, and a constant region has
// the flat shape.
//
// radius is the distance in pixels of the square ring of samples and must be
// at least 1; 1 examines the 3x3 neighbourhood, 2 the compass points of the 5x5
// window, and so on. Samples that fall outside the image take the nearest edge
// pixel (clamp-to-edge), which keeps a constant image constant out to its
// border and makes the result independent of how the image was padded — see
// internal/kernels' texture.go for the full sampling, bit-order and border
// rules.
//
// It returns [ErrLocalBinaryPattern] (wrapped) if img is nil or radius is below
// 1. An image with no pixels gives an empty map and no error. For a source
// already in grey, [LocalBinaryPatternGray] does the same work without the
// RGBA conversion.
//
// The input is never modified; the result has its own pixels.
func LocalBinaryPattern(img image.Image, radius int) (*image.Gray, error) {
	if img == nil {
		return nil, fmt.Errorf("%w: nil image", ErrLocalBinaryPattern)
	}
	if radius < 1 {
		return nil, fmt.Errorf("%w: radius is %d, and must be at least 1", ErrLocalBinaryPattern, radius)
	}
	src := ToRGBA(img)
	b := src.Bounds()
	dst := image.NewGray(image.Rect(0, 0, b.Dx(), b.Dy()))
	kernels.LocalBinaryPattern(dst.Pix, src.Pix, b.Dx(), b.Dy(), radius)
	return dst, nil
}

// LocalBinaryPatternGray is [LocalBinaryPattern] for a grey image, read in
// place: it allocates nothing for the input, where LocalBinaryPattern converts
// img to RGBA first (four bytes per pixel), and it is the entry point to use on
// a scanned page or any other image already reduced to grey. The grey byte IS
// the luminance, so for a grey image carrying the same values as the luminance
// of an RGB one the two produce the same codes. The Bounds, transparency (a
// grey image has no alpha), radius and error rules are [LocalBinaryPattern]'s,
// and a nil image returns [ErrLocalBinaryPattern] rather than panicking.
//
// The result is anchored at the origin; a sub-image with a non-zero Min or a
// padded stride is read at its own coordinates and the output is dense.
func LocalBinaryPatternGray(g *image.Gray, radius int) (*image.Gray, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: nil image", ErrLocalBinaryPattern)
	}
	if radius < 1 {
		return nil, fmt.Errorf("%w: radius is %d, and must be at least 1", ErrLocalBinaryPattern, radius)
	}
	b := g.Bounds()
	w, h := b.Dx(), b.Dy()
	dst := image.NewGray(image.Rect(0, 0, w, h))
	kernels.LocalBinaryPatternGray(dst.Pix, g.Pix[g.PixOffset(b.Min.X, b.Min.Y):], g.Stride, w, h, radius)
	return dst, nil
}

// LocalBinaryPatternHistogram counts a pattern map produced by
// [LocalBinaryPattern] into its ten texture classes and returns the ten-bin
// histogram: h[c] is the number of pixels whose code is c. The sum of h over
// the pixels of lbp is the number of in-range pixels, so two regions of
// different sizes are compared by dividing by the sum, and a region's histogram
// is a distribution over the classes listed on [LocalBinaryPattern].
//
// Only pixels inside lbp's Bounds are counted; a sub-image with a non-zero Min
// or a padded stride is read at its own coordinates. Values outside 0..9 —
// which [LocalBinaryPattern] cannot produce, but a hand-built *image.Gray can —
// are ignored rather than folded into a bin, so the sum is the number of
// in-range pixels. A nil map gives an all-zero histogram.
func LocalBinaryPatternHistogram(lbp *image.Gray) [10]int {
	var h [10]int
	if lbp == nil {
		return h
	}
	for y := lbp.Rect.Min.Y; y < lbp.Rect.Max.Y; y++ {
		o := lbp.PixOffset(lbp.Rect.Min.X, y)
		for _, v := range lbp.Pix[o : o+lbp.Rect.Dx()] {
			if v < 10 {
				h[v]++
			}
		}
	}
	return h
}
