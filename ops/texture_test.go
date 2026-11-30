// Copyright (c) 2026, the go-images authors
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

package ops

import (
	"errors"
	"fmt"
	"image"
	"image/color"
	"math"
	"strings"
	"testing"
)

// lbpDirections is the oracle's own copy of the documented bit order: sample i
// is counter-clockwise from the east, bit i. It is written out here rather than
// shared with the kernel so a reordering there is caught rather than followed.
var lbpDirections = [][2]int{{0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}, {1, 0}, {1, 1}}

// lbpNaive is an independent reference: it reads the eight clamped neighbour
// luminances by coordinate arithmetic, builds the ring as a STRING and counts
// transitions on the circular string, where the kernel carries the ring as an
// integer. Agreeing with it is evidence the bit plumbing and the transition
// counting are both right.
func lbpNaive(img *image.RGBA, radius int) *image.Gray {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	lum := func(x, y int) float64 {
		x = min(max(x, 0), w-1)
		y = min(max(y, 0), h-1)
		c := img.RGBAAt(b.Min.X+x, b.Min.Y+y)
		return float64(uint8(0.299*float64(c.R) + 0.587*float64(c.G) + 0.114*float64(c.B) + 0.5))
	}
	out := image.NewGray(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			centre := lum(x, y)
			var bits uint8
			for i, d := range lbpDirections {
				if lum(x+d[1]*radius, y+d[0]*radius) >= centre {
					bits |= 1 << uint(i)
				}
			}
			ring := fmt.Sprintf("%08b", bits) // bit 7 first
			transitions, ones := 0, strings.Count(ring, "1")
			for i := 0; i < 8; i++ {
				if ring[i] != ring[(i+1)%8] {
					transitions++
				}
			}
			var code uint8 = 9
			switch {
			case transitions == 0 && ones == 0:
				code = 0
			case transitions == 0:
				code = 8
			case transitions == 2:
				code = uint8(ones)
			}
			out.SetGray(x, y, color.Gray{Y: code})
		}
	}
	return out
}

// checkerboard returns a w*h RGBA of pure black and white alternating pixels,
// so every axis neighbour differs from the centre and every diagonal equal to
// it.
func checkerboard(w, h int, offset int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := uint8(0)
			if (x+y+offset)%2 == 0 {
				v = 255
			}
			img.SetRGBA(x, y, color.RGBA{v, v, v, 255})
		}
	}
	return img
}

func TestLocalBinaryPatternConstantBlock(t *testing.T) {
	// A constant block is the flat shape everywhere, border included: ">="
	// makes every sample equal the centre, so all eight bits are set.
	src := solid(5, 4, color.RGBA{100, 100, 100, 255})
	got, err := LocalBinaryPattern(src, 1)
	if err != nil {
		t.Fatal(err)
	}
	if b := got.Bounds(); b.Dx() != 5 || b.Dy() != 4 || b.Min != (image.Point{}) {
		t.Fatalf("bounds %v, want origin-anchored 5x4", b)
	}
	for y := 0; y < 4; y++ {
		for x := 0; x < 5; x++ {
			if c := got.GrayAt(x, y).Y; c != 8 {
				t.Fatalf("constant block at %d,%d = %d, want 8", x, y, c)
			}
		}
	}
	h := LocalBinaryPatternHistogram(got)
	if h[8] != 20 || sum10(h) != 20 {
		t.Fatalf("histogram %v (sum %d), want 20 in bin 8", h, sum10(h))
	}
	// The radius must not change a constant field, and must accept a radius
	// far larger than the image without panicking.
	for _, r := range []int{1, 2, 1000000, math.MaxInt} {
		got, err := LocalBinaryPattern(src, r)
		if err != nil {
			t.Fatalf("radius %d: %v", r, err)
		}
		if h := LocalBinaryPatternHistogram(got); h[8] != 20 {
			t.Fatalf("radius %d: histogram %v, want 20 in bin 8", r, h)
		}
	}
}

func TestLocalBinaryPatternAllBrightAndAllDarkNeighbourhoods(t *testing.T) {
	// Centre black, every neighbour white: all eight bits set, the all-one
	// ring, code 8.
	img := solid(5, 5, color.RGBA{255, 255, 255, 255})
	img.SetRGBA(2, 2, color.RGBA{0, 0, 0, 255})
	got, err := LocalBinaryPattern(img, 1)
	if err != nil {
		t.Fatal(err)
	}
	if c := got.GrayAt(2, 2).Y; c != 8 {
		t.Fatalf("all-bright neighbourhood = %d, want 8", c)
	}
	// Centre white, every neighbour black: the all-zero ring, code 0.
	img = solid(5, 5, color.RGBA{0, 0, 0, 255})
	img.SetRGBA(2, 2, color.RGBA{255, 255, 255, 255})
	got, err = LocalBinaryPattern(img, 1)
	if err != nil {
		t.Fatal(err)
	}
	if c := got.GrayAt(2, 2).Y; c != 0 {
		t.Fatalf("all-dark neighbourhood = %d, want 0", c)
	}
}

func TestLocalBinaryPatternAlternatingNeighbourhood(t *testing.T) {
	// A mid-grey centre whose eight neighbours alternate bright and dark,
	// clockwise from the east: the ring is 01010101, eight transitions, so the
	// pattern is irregular and every rotation of it lands in the same class.
	src := solid(9, 9, color.RGBA{90, 90, 90, 255})
	src.SetRGBA(4, 4, color.RGBA{128, 128, 128, 255})
	for i, d := range lbpDirections {
		v := uint8(0)
		if i%2 == 0 {
			v = 255
		}
		src.SetRGBA(4+d[1], 4+d[0], color.RGBA{v, v, v, 255})
	}
	got, err := LocalBinaryPattern(src, 1)
	if err != nil {
		t.Fatal(err)
	}
	if c := got.GrayAt(4, 4).Y; c != 9 {
		t.Fatalf("alternating ring = %d, want 9 (irregular)", c)
	}
	// Rotating the same alternating ring by one sample changes nothing: it is
	// still irregular. The rotation invariance the code buys is checked
	// exhaustively in TestLocalBinaryPatternRotationInvariance.
	rot := solid(9, 9, color.RGBA{90, 90, 90, 255})
	rot.SetRGBA(4, 4, color.RGBA{128, 128, 128, 255})
	for i, d := range lbpDirections {
		v := uint8(255)
		if i%2 == 0 {
			v = 0
		}
		rot.SetRGBA(4+d[1], 4+d[0], color.RGBA{v, v, v, 255})
	}
	if p, err := LocalBinaryPattern(rot, 1); err != nil || p.GrayAt(4, 4).Y != 9 {
		t.Fatalf("rotated alternating ring = %v, %v; want 9", p, err)
	}
	// On a black/white checkerboard a white pixel's axis neighbours are darker
	// and its diagonals are equal, so its interior ring is four isolated set
	// bits — four runs, the irregular class. A BLACK pixel's neighbours are
	// all at least as bright as it, so its ring is all ones: the flat class,
	// because "at least" makes black the darker end of the scale. (A circle of
	// radius 1 sampled bilinearly would blend the centre into every tap and
	// call the white pixels a flat field too; the square ring is why this test
	// can tell the two apart.)
	cb := checkerboard(9, 9, 0)
	p, err := LocalBinaryPattern(cb, 1)
	if err != nil {
		t.Fatal(err)
	}
	// The interior sees the full ring; the border samples clamp to the edge
	// pixels, which on a checkerboard copies the centre into some taps and
	// makes the corner rings irregular (9). Both are covered by the naive
	// oracle test; here the interior is checked by hand.
	for y := 1; y < 8; y++ {
		for x := 1; x < 8; x++ {
			want := uint8(9) // white pixel: four isolated brighter diagonals
			if (x+y)%2 == 1 {
				want = 8 // black pixel: every neighbour at least as bright
			}
			if c := p.GrayAt(x, y).Y; c != want {
				t.Fatalf("checkerboard interior %d,%d = %d, want %d", x, y, c, want)
			}
		}
	}
	for y := 0; y < 9; y++ {
		for x := 0; x < 9; x++ {
			if c := p.GrayAt(x, y).Y; c > 9 {
				t.Fatalf("checkerboard %d,%d = %d, outside the ten classes", x, y, c)
			}
		}
	}
	if h := LocalBinaryPatternHistogram(p); sum10(h) != 81 {
		t.Fatalf("checkerboard histogram sum %d, want 81", sum10(h))
	}
}

// TestLocalBinaryPatternExhaustiveRings drives all 256 possible 3x3 rings
// through the public function and compares every interior code with the naive
// string-based oracle.
func TestLocalBinaryPatternExhaustiveRings(t *testing.T) {
	for mask := 0; mask < 256; mask++ {
		img := solid(7, 7, color.RGBA{90, 90, 90, 255})
		img.SetRGBA(3, 3, color.RGBA{100, 100, 100, 255})
		for i, d := range lbpDirections {
			if mask>>uint(i)&1 == 1 {
				img.SetRGBA(3+d[1], 3+d[0], color.RGBA{200, 200, 200, 255})
			}
		}
		got, err := LocalBinaryPattern(img, 1)
		if err != nil {
			t.Fatal(err)
		}
		want := lbpNaive(img, 1)
		for y := 0; y < 7; y++ {
			for x := 0; x < 7; x++ {
				if g, w := got.GrayAt(x, y).Y, want.GrayAt(x, y).Y; g != w {
					t.Fatalf("mask %08b at %d,%d: got %d, naive %d", mask, x, y, g, w)
				}
			}
		}
	}
}

// TestLocalBinaryPatternRotationInvariance checks the property the uniform
// encoding exists for: the same shape rotated to any of the eight compass
// positions gets the same code.
func TestLocalBinaryPatternRotationInvariance(t *testing.T) {
	for run := 1; run < 8; run++ { // a run of `run` bright neighbours, at each start
		for start := 0; start < 8; start++ {
			img := solid(7, 7, color.RGBA{90, 90, 90, 255})
			img.SetRGBA(3, 3, color.RGBA{100, 100, 100, 255})
			for j := 0; j < run; j++ {
				d := lbpDirections[(start+j)%8]
				img.SetRGBA(3+d[1], 3+d[0], color.RGBA{200, 200, 200, 255})
			}
			got, err := LocalBinaryPattern(img, 1)
			if err != nil {
				t.Fatal(err)
			}
			if c := got.GrayAt(3, 3).Y; int(c) != run {
				t.Fatalf("run %d starting at %d: code %d, want %d", run, start, c, run)
			}
		}
	}
}

func TestLocalBinaryPatternRadiusSelectsTheScale(t *testing.T) {
	// One bright pixel two steps west of the centre: visible at radius 2 only.
	img := solid(9, 9, color.RGBA{90, 90, 90, 255})
	img.SetRGBA(4, 4, color.RGBA{100, 100, 100, 255})
	img.SetRGBA(2, 4, color.RGBA{200, 200, 200, 255})
	for _, c := range []struct{ radius, want int }{{1, 0}, {2, 1}, {3, 0}} {
		got, err := LocalBinaryPattern(img, c.radius)
		if err != nil {
			t.Fatal(err)
		}
		if v := got.GrayAt(4, 4).Y; int(v) != c.want {
			t.Fatalf("radius %d: code %d at the centre, want %d", c.radius, v, c.want)
		}
	}
}

// TestLocalBinaryPatternMatchesNaive runs the public function against the
// coordinate-arithmetic oracle on pseudo-random images, including sub-images,
// several radii and every shape from 1x1 up.
func TestLocalBinaryPatternMatchesNaive(t *testing.T) {
	for seed, geo := range []struct{ w, h int }{
		{1, 1}, {1, 7}, {7, 1}, {2, 2}, {3, 3}, {5, 4}, {4, 5}, {17, 13}, {64, 64},
	} {
		img := image.NewRGBA(image.Rect(0, 0, geo.w, geo.h))
		for i := range img.Pix {
			img.Pix[i] = uint8((i*37 + seed*11) % 256)
		}
		for i := 3; i < len(img.Pix); i += 4 {
			img.Pix[i] = 255 // opaque, so alpha premultiplication is identity
		}
		for _, radius := range []int{1, 2, 3} {
			got, err := LocalBinaryPattern(img, radius)
			if err != nil {
				t.Fatal(err)
			}
			want := lbpNaive(img, radius)
			for y := 0; y < geo.h; y++ {
				for x := 0; x < geo.w; x++ {
					if g, w := got.GrayAt(x, y).Y, want.GrayAt(x, y).Y; g != w {
						t.Fatalf("%dx%d radius %d at %d,%d: got %d, naive %d", geo.w, geo.h, radius, x, y, g, w)
					}
				}
			}
		}
	}
}

func TestLocalBinaryPatternSubImage(t *testing.T) {
	// A non-origin sub-image must read its own pixels and produce the same map
	// as an independently assembled origin-anchored copy of them.
	base := image.NewRGBA(image.Rect(0, 0, 40, 30))
	for i := range base.Pix {
		base.Pix[i] = uint8((i*53 + i/7) % 256)
	}
	for i := 3; i < len(base.Pix); i += 4 {
		base.Pix[i] = 255
	}
	r := image.Rect(5, 3, 33, 25)
	sub := base.SubImage(r).(*image.RGBA)
	got, err := LocalBinaryPattern(sub, 2)
	if err != nil {
		t.Fatal(err)
	}
	// Build the same pixels at the origin by direct copying.
	flat := image.NewRGBA(image.Rect(0, 0, r.Dx(), r.Dy()))
	for y := 0; y < r.Dy(); y++ {
		copy(flat.Pix[y*flat.Stride:y*flat.Stride+r.Dx()*4], base.Pix[(r.Min.Y+y)*base.Stride+r.Min.X*4:(r.Min.Y+y)*base.Stride+r.Min.X*4+r.Dx()*4])
	}
	want, err := LocalBinaryPattern(flat, 2)
	if err != nil {
		t.Fatal(err)
	}
	if got.Bounds() != want.Bounds() {
		t.Fatalf("sub-image bounds %v, flattened %v", got.Bounds(), want.Bounds())
	}
	for i := range got.Pix {
		if got.Pix[i] != want.Pix[i] {
			t.Fatalf("sub-image differs at byte %d: %d vs %d", i, got.Pix[i], want.Pix[i])
		}
	}
}

func TestLocalBinaryPatternIgnoresAlphaAndSeparatesOutput(t *testing.T) {
	// Alpha is not part of the texture: two images with the same colours but
	// different alpha must give the same pattern, and the input must be left
	// alone.
	a := image.NewRGBA(image.Rect(0, 0, 8, 8))
	for i := 0; i < len(a.Pix); i += 4 {
		a.Pix[i], a.Pix[i+1], a.Pix[i+2] = uint8(i*13%256), uint8(i*7%256), uint8(i*3%256)
		a.Pix[i+3] = 255
	}
	b := image.NewRGBA(a.Rect)
	copy(b.Pix, a.Pix)
	for i := 3; i < len(b.Pix); i += 4 {
		b.Pix[i] = uint8(i * 5) // a spread of alphas, same colours
	}
	before := append([]uint8(nil), a.Pix...)
	pa, err := LocalBinaryPattern(a, 1)
	if err != nil {
		t.Fatal(err)
	}
	pb, err := LocalBinaryPattern(b, 1)
	if err != nil {
		t.Fatal(err)
	}
	for i := range pa.Pix {
		if pa.Pix[i] != pb.Pix[i] {
			t.Fatalf("alpha changed the pattern at %d: %d vs %d", i, pa.Pix[i], pb.Pix[i])
		}
	}
	if string(before) != string(a.Pix) {
		t.Fatal("the input was modified")
	}
	if &pa.Pix[0] == &a.Pix[0] {
		t.Fatal("the output aliases the input")
	}
}

func TestLocalBinaryPatternErrorsAndEmpty(t *testing.T) {
	if _, err := LocalBinaryPattern(nil, 1); !errors.Is(err, ErrLocalBinaryPattern) {
		t.Fatalf("nil image: %v", err)
	}
	for _, radius := range []int{0, -1, -1000} {
		if _, err := LocalBinaryPattern(solid(3, 3, color.RGBA{1, 2, 3, 255}), radius); !errors.Is(err, ErrLocalBinaryPattern) {
			t.Fatalf("radius %d: %v", radius, err)
		}
	}
	// An empty image is not an error: it has no pixel to describe.
	got, err := LocalBinaryPattern(image.NewRGBA(image.Rect(0, 0, 0, 0)), 1)
	if err != nil || !got.Bounds().Empty() {
		t.Fatalf("empty image: %v %v", got, err)
	}
	if h := LocalBinaryPatternHistogram(got); sum10(h) != 0 {
		t.Fatalf("empty histogram %v", h)
	}
}

func TestLocalBinaryPatternHistogram(t *testing.T) {
	// A hand-built map with one of each class 0..9, an extra 7, and an
	// out-of-range 200 that must be ignored.
	m := image.NewGray(image.Rect(0, 0, 12, 1))
	for i := 0; i < 10; i++ {
		m.Pix[i] = uint8(i)
	}
	m.Pix[10], m.Pix[11] = 200, 7
	h := LocalBinaryPatternHistogram(m)
	for i := 0; i < 10; i++ {
		want := 1
		if i == 7 {
			want = 2
		}
		if h[i] != want {
			t.Errorf("class %d count %d, want %d", i, h[i], want)
		}
	}
	if sum10(h) != 11 {
		t.Fatalf("sum %d, want 11 (the 200 ignored)", sum10(h))
	}
	// A sub-image with a padded stride reads only its own rectangle.
	pad := image.NewGray(image.Rect(0, 0, 10, 10))
	pad.Stride = 20
	pad.Pix = make([]uint8, pad.Stride*10)
	for y := 0; y < 10; y++ {
		for x := 0; x < 10; x++ {
			pad.Pix[y*pad.Stride+x] = 9    // in the sub-rectangle
			pad.Pix[y*pad.Stride+10+x] = 0 // padding, out of bounds
		}
	}
	sub := pad.SubImage(image.Rect(2, 1, 6, 5)).(*image.Gray)
	if h := LocalBinaryPatternHistogram(sub); h[9] != 16 || sum10(h) != 16 {
		t.Fatalf("sub-image histogram %v, want 16 in class 9", h)
	}
	// Nil gives zeros, not a panic.
	if h := LocalBinaryPatternHistogram(nil); sum10(h) != 0 {
		t.Fatalf("nil histogram %v", h)
	}
}

func sum10(h [10]int) int {
	s := 0
	for _, n := range h {
		s += n
	}
	return s
}

// FuzzLocalBinaryPattern checks the invariants a texture map must hold on any
// input at all: every code is one of the ten classes, the histogram counts
// every pixel exactly once, and no radius — including one far larger than the
// image — can panic or produce an out-of-range code.
func FuzzLocalBinaryPattern(f *testing.F) {
	f.Add(uint8(0), uint8(0), uint8(1), []byte{})
	f.Add(uint8(5), uint8(4), uint8(1), []byte{0, 0, 0, 255, 255, 255, 255, 255})
	f.Add(uint8(9), uint8(9), uint8(3), []byte{})
	f.Add(uint8(1), uint8(1), uint8(127), []byte{1, 2, 3, 255})
	f.Add(uint8(8), uint8(8), uint8(9), []byte{})
	f.Fuzz(func(t *testing.T, w, h, radius uint8, pix []byte) {
		img := image.NewRGBA(image.Rect(0, 0, int(w), int(h)))
		copy(img.Pix, pix)
		for i := 3; i < len(img.Pix); i += 4 {
			img.Pix[i] = 255
		}
		lbp, err := LocalBinaryPattern(img, int(radius)+1)
		if err != nil {
			t.Fatalf("valid radius rejected: %v", err)
		}
		if got, want := lbp.Bounds().Dx()*lbp.Bounds().Dy(), int(w)*int(h); got != want {
			t.Fatalf("map has %d pixels, want %d", got, want)
		}
		for _, v := range lbp.Pix {
			if v > 9 {
				t.Fatalf("code %d is outside the ten classes", v)
			}
		}
		if got := sum10(LocalBinaryPatternHistogram(lbp)); got != int(w)*int(h) {
			t.Fatalf("histogram counts %d pixels, want %d", got, int(w)*int(h))
		}
	})
}

// The codes below are FIXTURES, pinned so a change to the class mapping fails
// loudly. Each is the code for a run of consecutive brighter neighbours — one
// run, so two circular transitions — and the expected values follow the
// encoding on the public function directly: the run length, with 0 for the
// all-dark ring and 8 for the all-bright one. The irregular rings that follow
// are the ones with more than two transitions.
func TestLocalBinaryPatternFixtureCodes(t *testing.T) {
	// ringMask lists which of the eight samples are bright (bit i = direction i).
	cases := []struct {
		name string
		ring uint8
		want uint8
	}{
		{"flat: no brighter neighbour", 0x00, 0},
		{"flat: every neighbour equal or brighter", 0xFF, 8},
		{"single east edge", 0x01, 1},
		{"two adjacent", 0x03, 2},
		{"three adjacent (corner)", 0x07, 3},
		{"four adjacent (step edge)", 0x0F, 4},
		{"five adjacent", 0x1F, 5},
		{"six adjacent", 0x3F, 6},
		{"seven adjacent (thin dark line)", 0x7F, 7},
		{"alternating: irregular", 0x55, 9},
		{"opposite pair: irregular", 0x11, 9},
		{"checkerboard ring: irregular", 0xAA, 9},
	}
	for _, c := range cases {
		img := solid(5, 5, color.RGBA{90, 90, 90, 255})
		img.SetRGBA(2, 2, color.RGBA{100, 100, 100, 255})
		for i, d := range lbpDirections {
			if c.ring>>uint(i)&1 == 1 {
				img.SetRGBA(2+d[1], 2+d[0], color.RGBA{180, 180, 180, 255})
			}
		}
		got, err := LocalBinaryPattern(img, 1)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if g := got.GrayAt(2, 2).Y; g != c.want {
			t.Errorf("%s (ring %08b): code %d, want %d", c.name, c.ring, g, c.want)
		}
	}
}

// TestLocalBinaryPatternGrayMatchesRGB pins the grey entry point to the RGB one:
// for a grey image whose byte values equal the byte luminance of an RGBA one,
// the two maps agree, sub-image handling included.
func TestLocalBinaryPatternGrayMatchesRGB(t *testing.T) {
	// Premultiplied-safe grey colours: r=g=b=v gives luminance v exactly.
	base := image.NewRGBA(image.Rect(0, 0, 21, 17))
	g := image.NewGray(base.Rect)
	for y := 0; y < 17; y++ {
		for x := 0; x < 21; x++ {
			v := uint8((x*31 + y*17 + x*y*7) % 256)
			base.SetRGBA(x, y, color.RGBA{v, v, v, 255})
			g.SetGray(x, y, color.Gray{v})
		}
	}
	sub := g.SubImage(image.Rect(3, 2, 19, 15)).(*image.Gray)
	subRGB := base.SubImage(image.Rect(3, 2, 19, 15))
	for _, radius := range []int{1, 2, 4} {
		want, err := LocalBinaryPattern(subRGB, radius)
		if err != nil {
			t.Fatal(err)
		}
		got, err := LocalBinaryPatternGray(sub, radius)
		if err != nil {
			t.Fatal(err)
		}
		if got.Bounds() != want.Bounds() {
			t.Fatalf("radius %d: bounds %v, want %v", radius, got.Bounds(), want.Bounds())
		}
		for i := range got.Pix {
			if got.Pix[i] != want.Pix[i] {
				t.Fatalf("radius %d: grey map byte %d is %d, RGB %d", radius, i, got.Pix[i], want.Pix[i])
			}
		}
	}
	// A padded, non-origin sub-image reads its own bytes.
	pad := image.NewGray(image.Rect(0, 0, 30, 20))
	pad.Stride = 40
	pad.Pix = make([]uint8, pad.Stride*20)
	for y := 0; y < 20; y++ {
		for x := 0; x < 30; x++ {
			pad.Pix[y*pad.Stride+x] = uint8(x * y)
		}
		for x := 30; x < 40; x++ {
			pad.Pix[y*pad.Stride+x] = 255 // padding that must not be read
		}
	}
	padded := pad.SubImage(image.Rect(4, 3, 26, 18)).(*image.Gray)
	dense := image.NewGray(image.Rect(0, 0, 22, 15))
	for y := 0; y < 15; y++ {
		copy(dense.Pix[y*dense.Stride:], padded.Pix[y*padded.Stride:y*padded.Stride+22])
	}
	got, err := LocalBinaryPatternGray(padded, 1)
	if err != nil {
		t.Fatal(err)
	}
	want, err := LocalBinaryPatternGray(dense, 1)
	if err != nil {
		t.Fatal(err)
	}
	for i := range got.Pix {
		if got.Pix[i] != want.Pix[i] {
			t.Fatalf("padded sub-image byte %d: %d vs %d", i, got.Pix[i], want.Pix[i])
		}
	}
	// A radius larger than the image is clamped, not an overflow: the whole
	// map is the edge-clamped result.
	if _, err := LocalBinaryPatternGray(g, math.MaxInt); err != nil {
		t.Fatalf("huge radius: %v", err)
	}
	// Errors and empty input behave as the RGB entry point.
	if _, err := LocalBinaryPatternGray(nil, 1); !errors.Is(err, ErrLocalBinaryPattern) {
		t.Fatalf("nil: %v", err)
	}
	if _, err := LocalBinaryPatternGray(image.NewGray(image.Rect(0, 0, 4, 4)), 0); !errors.Is(err, ErrLocalBinaryPattern) {
		t.Fatalf("radius 0: %v", err)
	}
	for _, empty := range []*image.Gray{image.NewGray(image.Rect(0, 0, 0, 0)), image.NewGray(image.Rect(0, 0, 0, 9))} {
		out, err := LocalBinaryPatternGray(empty, 1)
		if err != nil || !out.Bounds().Empty() {
			t.Fatalf("empty %v: %v %v", empty.Bounds(), out, err)
		}
	}
}
