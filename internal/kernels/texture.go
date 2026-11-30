// Copyright (c) 2026, the go-images authors
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

package kernels

// Local binary pattern kernel.
//
// # Sampling
//
// Eight samples are taken on the square ring of the given radius R: the four
// axis neighbours at (row±R, col) and (row, col±R) and the four diagonals at
// (row±R, col±R). At R = 1 these are exactly the eight pixels of the 3x3
// neighbourhood — the original LBP_8,1 operator of Ojala, Pietikäinen and
// Mäenpää (2002). At R = 2 they are the compass points and diagonals of the
// 5x5 window, and so on: the radius selects the scale without changing the
// cost, which is eight taps per pixel whatever the radius.
//
// ⛔ INTEGER SAMPLES, NOT A CIRCLE. A circle of radius 1 puts its diagonal
// samples at 0.7071 pixels, and sampling there bilinearly BLENDS the centre
// pixel back into its own diagonal samples: on a black/white checkerboard
// every sample of a black centre then reads above it and the flat class
// results, so the highest-frequency texture there is would be indistinguishable
// from a constant field. The square ring samples whole pixels, so the diagonal
// taps see the actual diagonal neighbours and a checkerboard reads as a
// non-uniform ring (code 9). The
// trade is a slightly anisotropic footprint at R > 1; the operator is not
// claimed to be rotation invariant in its SAMPLING, only in its CODE (below),
// and the doc comment on the public function says so.
//
// # Bit order and the code
//
// Samples are visited counter-clockwise from the east: east, north-east,
// north, north-west, west, south-west, south, south-east, with sample i in bit
// i. A bit is set when the sample is at least as bright as the centre — the
// comparison is ">=", not ">", matching Ojala's sign function s(g_p - g_c) and
// scikit-image's `texture[i] - image[r, c] >= 0`. The consequence is that a
// constant neighbourhood is all ones, not all zeros: LBP measures shape, and a
// flat patch has the flat shape.
//
// The uniform encoding counts the circular 0/1 transitions of the eight bits:
//
//	bits all 0                     -> code 0  (every neighbour darker)
//	bits all 1                     -> code 8  (every neighbour at least as bright)
//	exactly two transitions        -> code n, the length of the single run of
//	                                  one-bits, in 1..7 (edges and corners)
//	anything else                  -> code 9  (irregular: noise, fine texture)
//
// Codes 0..9 are ten classes that fit one byte, and the code is rotation
// invariant: rotating the ring permutes its bits and changes neither the
// transition count nor the run length.
//
// # Borders
//
// A sample outside the image takes the nearest edge pixel (clamp-to-edge),
// the addressing every convolution in this package uses. ⛔ IT IS NOT A
// CONSTANT ZERO: a zero border would turn every pixel near the edge of a dark
// image into a bright edge and a constant field into a textured one at its
// border, so the same piece of wall would describe two different textures
// depending on whether it was cropped. Clamping keeps a constant image
// constant out to its edge and makes the result independent of how the image
// was padded.

// lbpDirection lists the eight samples in bit order, counter-clockwise from
// the east. The order only fixes how a ring is written down; the uniform code
// is invariant to where the ring starts.
var lbpDirection = [8]struct{ dr, dc int }{
	{0, +1},  // east
	{-1, +1}, // north-east
	{-1, 0},  // north
	{-1, -1}, // north-west
	{0, -1},  // west
	{+1, -1}, // south-west
	{+1, 0},  // south
	{+1, +1}, // south-east
}

// lbpCode returns the uniform code, in [0, 9], of the neighbourhood of the
// pixel at (x, y) of the width*height luminance plane lum, sampled on the
// square ring of the given radius with clamp-to-edge borders.
func lbpCode(lum []float64, width, height, x, y, radius int) uint8 {
	centre := lum[y*width+x]
	var bits uint8
	for i, d := range lbpDirection {
		sx := x + d.dc*radius
		sy := y + d.dr*radius
		if sx < 0 {
			sx = 0
		} else if sx >= width {
			sx = width - 1
		}
		if sy < 0 {
			sy = 0
		} else if sy >= height {
			sy = height - 1
		}
		if lum[sy*width+sx] >= centre {
			bits |= 1 << uint(i)
		}
	}
	return UniformCode8(bits)
}

// UniformCode8 maps the eight-bit ring bits (sample i in bit i, in the
// counter-clockwise order documented above) to its rotation-invariant uniform
// code in [0, 9]. It is the exact encoding of scikit-image's method="uniform"
// at P = 8: 0 for the all-zero ring, 8 for the all-one ring, the run length
// 1..7 of a ring with exactly two transitions, and 9 for every other ring.
//
// Of the 256 rings, 58 are uniform — 2 constant ones plus P*(P-1) = 56 with a
// single run — so the nine uniform codes cover 58 of the 256 possible
// neighbourhoods and code 9 absorbs the remaining 198.
func UniformCode8(bits uint8) uint8 {
	ones := 0
	for i := 0; i < 8; i++ {
		ones += int(bits>>uint(i)) & 1
	}
	transitions := 0
	for i := 0; i < 8; i++ {
		if (bits>>uint(i))&1 != (bits>>uint((i+1)&7))&1 {
			transitions++
		}
	}
	switch {
	case transitions == 0:
		if ones == 0 {
			return 0
		}
		return 8
	case transitions == 2:
		return uint8(ones)
	default:
		return 9
	}
}

// LocalBinaryPattern writes the rotation-invariant uniform 8-neighbour local
// binary pattern map of the width*height RGBA image src into dst, one byte per
// pixel with a value in [0, 9]. The luminance is Rec. 601 at byte precision
// (the one Grayscale and Histogram use), so an RGB image and its grey copy
// describe the same texture; the neighbourhood is sampled on the square ring
// of the given integer radius with clamp-to-edge borders. See the file comment
// for the sampling order, the code mapping and the border rule. The caller
// (ops.LocalBinaryPattern) has validated radius >= 1.
func LocalBinaryPattern(dst, src []uint8, width, height, radius int) {
	if width <= 0 || height <= 0 || len(dst) < width*height {
		return
	}
	// ⛔ SATURATE THE RADIUS, so an absurd one is a no-op rather than an
	// overflow. Once radius >= width-1 (and height-1) every sample on every
	// pixel clamps to the far edge, and any larger radius produces exactly the
	// same map; clamping here keeps x±radius inside int for every x and makes a
	// radius of a million on a 3x3 image give that image's border result
	// instead of a wrapped negative index.
	if limit := max(width, height) - 1; radius > limit {
		radius = limit
	}
	lum := make([]float64, width*height)
	for i := range lum {
		j := i * 4
		lum[i] = float64(ClampByte(0.299*float64(src[j]) + 0.587*float64(src[j+1]) + 0.114*float64(src[j+2])))
	}
	forLines(height, width, func(lo, hi int) {
		for y := lo; y < hi; y++ {
			row := y * width
			for x := 0; x < width; x++ {
				dst[row+x] = lbpCode(lum, width, height, x, y, radius)
			}
		}
	})
}

// LocalBinaryPatternGray is LocalBinaryPattern for a grey image held as bytes:
// srcStride is the row stride of src, and the width*height pixels starting at
// src[0] are the image. The grey byte IS the luminance, so no RGBA expansion
// happens and a 1-byte-per-pixel page stays 1 byte per pixel while it is
// described. For a grey image byte-for-byte equal to the luminance of an RGB
// one, the two functions produce the same codes. The caller
// (ops.LocalBinaryPatternGray) has validated radius >= 1 and the source span.
func LocalBinaryPatternGray(dst, src []uint8, srcStride, width, height, radius int) {
	if width <= 0 || height <= 0 || len(dst) < width*height {
		return
	}
	if limit := max(width, height) - 1; radius > limit {
		radius = limit
	}
	lum := make([]float64, width*height)
	for y := 0; y < height; y++ {
		row := src[y*srcStride : y*srcStride+width]
		for x, v := range row {
			lum[y*width+x] = float64(v)
		}
	}
	forLines(height, width, func(lo, hi int) {
		for y := lo; y < hi; y++ {
			row := y * width
			for x := 0; x < width; x++ {
				dst[row+x] = lbpCode(lum, width, height, x, y, radius)
			}
		}
	})
}
