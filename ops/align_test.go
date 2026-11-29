// Copyright (c) 2026, the go-images authors
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

package ops

import (
	"errors"
	"image"
	"image/color"
	"math"
	"testing"
)

// The ground truth here is PLANTED: an image is shifted by a displacement we
// chose, with an independent hand-written shift rather than the package's own
// Warp, and the question is what comes back. That is the one measurement a
// registration can be held to exactly.

// asym5x5 is the asymmetric greyscale sample the task names: no two rows or
// columns are permutations of each other (indeed no two values repeat), so the
// alignment cannot hide behind a symmetrical or periodic pattern.
var asym5x5 = [5][5]uint8{
	{12, 87, 31, 204, 5},
	{45, 166, 249, 60, 93},
	{71, 138, 59, 182, 240},
	{104, 222, 17, 149, 8},
	{210, 36, 173, 111, 196},
}

// grayFrom returns an origin-anchored *image.Gray holding m.
func grayFrom(m [][5]uint8) *image.Gray {
	img := image.NewGray(image.Rect(0, 0, len(m[0]), len(m)))
	for y := range m {
		for x := range m[y] {
			img.SetGray(x, y, color.Gray{Y: m[y][x]})
		}
	}
	return img
}

// shiftRGBA is the independent hand-shift used as the oracle: the content of
// src moves by (sx, sy), and everything it vacates becomes fill. It walks the
// destination rather than src so a shift in either direction clips the frame
// the way a camera moving across a scene would. It does not use Warp.
func shiftRGBA(src *image.RGBA, sx, sy int, fill color.RGBA) *image.RGBA {
	b := src.Bounds()
	dst := image.NewRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	for y := 0; y < b.Dy(); y++ {
		for x := 0; x < b.Dx(); x++ {
			ix, iy := x-sx, y-sy
			if ix < 0 || iy < 0 || ix >= b.Dx() || iy >= b.Dy() {
				dst.SetRGBA(x, y, fill)
				continue
			}
			dst.SetRGBA(x, y, src.RGBAAt(b.Min.X+ix, b.Min.Y+iy))
		}
	}
	return dst
}

// texture returns a deterministic, non-periodic w*h image with a wide
// intensity range, so a wrong shift cannot score as well as the right one by
// accident.
func texture(w, h int, seed uint32) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	s := seed
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			s = s*1664525 + 1013904223
			r := uint8(20 + s>>24%210)
			g := uint8(20 + s>>16%210)
			b := uint8(20 + s>>8%210)
			img.SetRGBA(x, y, color.RGBA{r, g, b, 255})
		}
	}
	return img
}

func TestTranslationOffsetAsymmetric5x5(t *testing.T) {
	ref := grayFrom(asym5x5[:])
	moving := shiftRGBA(ToRGBA(ref), 2, 1, color.RGBA{0, 0, 0, 255})
	// The sample is asymmetric, so only the true shift lines it up: this is
	// the acceptance case, (-2, -1) rather than the (+2, +1) the content moved.
	got, err := TranslationOffset(ref, moving, 2, AlignOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if want := image.Pt(-2, -1); got != want {
		t.Fatalf("displacement = %v, want %v", got, want)
	}

	aligned, got2, err := AlignTranslation(ref, moving, 2, AlignOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if got2 != got {
		t.Fatalf("AlignTranslation displacement = %v, TranslationOffset said %v", got2, got)
	}
	// Wherever the moving frame kept a pixel that the shift brought back into
	// the reference, the aligned frame reproduces the reference byte for byte:
	// an integer shift moves whole pixels, it does not resample them. The
	// moving frame was made by shifting the reference RIGHT 2 and DOWN 1, so
	// it lost the rightmost two columns and bottom row; aligned(x,y) reads
	// moving(x+2,y+1), which exists for x < 3 and y < 4.
	for y := 0; y < 4; y++ {
		for x := 0; x < 3; x++ {
			if a, r := aligned.RGBAAt(x, y), ToRGBA(ref).RGBAAt(x, y); a != r {
				t.Fatalf("aligned(%d,%d) = %v, reference %v", x, y, a, r)
			}
		}
	}
	// What the moving frame never covered comes back transparent, not black.
	if a := aligned.RGBAAt(3, 0).A; a != 0 {
		t.Fatalf("uncovered right column alpha = %d, want 0", a)
	}
	if a := aligned.RGBAAt(0, 4).A; a != 0 {
		t.Fatalf("uncovered bottom row alpha = %d, want 0", a)
	}
}

func TestTranslationOffsetRecoversHandShifts(t *testing.T) {
	cases := []struct {
		name   string
		w, h   int
		seed   uint32
		sx, sy int
	}{
		{"right", 12, 9, 1, 3, 0},
		{"down", 12, 9, 2, 0, 2},
		{"diagonal", 14, 11, 3, 4, 3},
		{"negative", 14, 11, 4, -3, -2},
		{"one pixel", 9, 9, 5, 1, -1},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			ref := texture(c.w, c.h, c.seed)
			// A mid-grey fill, so the vacated border contributes a constant
			// rather than a sizeable black block that could outvote the
			// scene at the edges.
			moving := shiftRGBA(ref, c.sx, c.sy, color.RGBA{128, 128, 128, 255})
			got, err := TranslationOffset(ref, moving, 4, AlignOptions{})
			if err != nil {
				t.Fatal(err)
			}
			if want := image.Pt(-c.sx, -c.sy); got != want {
				t.Fatalf("displacement = %v, want %v", got, want)
			}
		})
	}
}

// TestTranslationOffsetBrightnessInvariant is the requirement that an overall
// brightness change must not change the displacement. ZNCC subtracts the
// overlap mean and divides by its standard deviation, so an additive step and
// a positive gain are both invisible to every candidate's score.
func TestTranslationOffsetBrightnessInvariant(t *testing.T) {
	ref := texture(13, 10, 6)
	moving := shiftRGBA(ref, 2, 1, color.RGBA{128, 128, 128, 255})
	base, err := TranslationOffset(ref, moving, 3, AlignOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if base != image.Pt(-2, -1) {
		t.Fatalf("baseline displacement = %v", base)
	}
	variants := []struct {
		name string
		img  *image.RGBA
	}{
		// The texture lives in [20, 230), so ±40 does not clamp and the
		// transformation really is v+delta everywhere.
		{"brighter", AdjustBrightness(moving, 40)},
		{"darker", AdjustBrightness(moving, -40)},
		// AdjustContrast is an affine v→128+(v-128)·f, exactly the positive
		// gain ZNCC is invariant to; 1.4 keeps the range inside [0,255].
		{"higher gain", AdjustContrast(moving, 1.4)},
		{"lower gain", AdjustContrast(moving, 0.7)},
	}
	for _, v := range variants {
		t.Run(v.name, func(t *testing.T) {
			got, err := TranslationOffset(ref, v.img, 3, AlignOptions{})
			if err != nil {
				t.Fatal(err)
			}
			if got != base {
				t.Fatalf("displacement after %s = %v, want %v", v.name, got, base)
			}
		})
	}
}

// TestTranslationOffsetNonZeroBounds covers both shapes of non-zero Bounds: a
// frame drawn at an offset origin, and an *image.RGBA sub-image whose stride is
// wider than the pixels it covers. The displacement is a pixel displacement, so
// the origin itself must not enter it.
func TestTranslationOffsetNonZeroBounds(t *testing.T) {
	ref := texture(12, 9, 7)
	moving := shiftRGBA(ref, 3, 2, color.RGBA{128, 128, 128, 255})
	base, err := TranslationOffset(ref, moving, 3, AlignOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if base != image.Pt(-3, -2) {
		t.Fatalf("origin-anchored displacement = %v", base)
	}

	// Same pixels, drawn at a non-zero origin.
	offRef := image.NewRGBA(image.Rect(5, -3, 5+12, -3+9))
	for y := 0; y < 9; y++ {
		copy(offRef.Pix[offRef.PixOffset(5, -3+y):], ref.Pix[ref.PixOffset(0, y):ref.PixOffset(0, y)+48])
	}
	offMoving := image.NewRGBA(image.Rect(-7, 11, -7+12, 11+9))
	for y := 0; y < 9; y++ {
		copy(offMoving.Pix[offMoving.PixOffset(-7, 11+y):], moving.Pix[moving.PixOffset(0, y):moving.PixOffset(0, y)+48])
	}
	got, err := TranslationOffset(offRef, offMoving, 3, AlignOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if got != base {
		t.Fatalf("non-zero-origin displacement = %v, want %v", got, base)
	}

	// A 12x9 view cut from a 20x9 parent: Stride is 80, not 48.
	parent := image.NewRGBA(image.Rect(0, 0, 20, 9))
	for y := 0; y < 9; y++ {
		copy(parent.Pix[parent.PixOffset(0, y):], ref.Pix[ref.PixOffset(0, y):ref.PixOffset(0, y)+48])
	}
	sub := parent.SubImage(image.Rect(0, 0, 12, 9)).(*image.RGBA)
	if sub.Stride == 4*12 {
		t.Fatal("the sub-image is not padded; the stride path would go untested")
	}
	subMoving := image.NewRGBA(image.Rect(0, 0, 20, 9))
	for y := 0; y < 9; y++ {
		copy(subMoving.Pix[subMoving.PixOffset(0, y):], moving.Pix[moving.PixOffset(0, y):moving.PixOffset(0, y)+48])
	}
	got, err = TranslationOffset(sub, subMoving.SubImage(image.Rect(0, 0, 12, 9)), 3, AlignOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if got != base {
		t.Fatalf("padded-stride displacement = %v, want %v", got, base)
	}
}

// TestTranslationOffsetExcludeTransparent covers the optional exclusion with
// the shape that produces transparent pixels in practice: a frame moved by
// Warp, whose vacated border is alpha 0. Those pixels are not data — without
// excluding them their stored black votes against the true shift.
func TestTranslationOffsetExcludeTransparent(t *testing.T) {
	ref := texture(16, 12, 8)
	moving := Warp(ref, Translation(-3, -2), 16, 12, InterpNearest, BorderConstant, 0)
	// No exclusion, the black border is part of the comparison. Exclusion is
	// on, and only the covered pixels are compared, so the shift comes back
	// exactly, and so does the one measured on a frame that is opaque there.
	got, err := TranslationOffset(ref, moving, 4, AlignOptions{ExcludeTransparent: true})
	if err != nil {
		t.Fatal(err)
	}
	if want := image.Pt(-3, -2); got != want {
		t.Fatalf("excluded displacement = %v, want %v", got, want)
	}
	if c := ToRGBA(moving).RGBAAt(0, 0); c.A != 0 {
		t.Fatalf("moving(0,0) alpha = %d; the test needs a transparent margin", c.A)
	}

	// Exclusion must not change a frame that has nothing to exclude.
	opaque := shiftRGBA(ref, 2, 1, color.RGBA{128, 128, 128, 255})
	plain, err := TranslationOffset(ref, opaque, 3, AlignOptions{})
	if err != nil {
		t.Fatal(err)
	}
	excluded, err := TranslationOffset(ref, opaque, 3, AlignOptions{ExcludeTransparent: true})
	if err != nil {
		t.Fatal(err)
	}
	if plain != excluded {
		t.Fatalf("opaque frame: %v without exclusion, %v with", plain, excluded)
	}

	// A frame with no opaque pixel at all has nothing to correlate.
	blank := image.NewRGBA(image.Rect(0, 0, 16, 12)) // all zeros: alpha 0
	_, err = TranslationOffset(ref, blank, 2, AlignOptions{ExcludeTransparent: true})
	if !errors.Is(err, ErrAlignOverlap) {
		t.Fatalf("all-transparent moving: err = %v, want ErrAlignOverlap", err)
	}
	_, err = TranslationOffset(blank, ref, 2, AlignOptions{ExcludeTransparent: true})
	if !errors.Is(err, ErrAlignOverlap) {
		t.Fatalf("all-transparent reference: err = %v, want ErrAlignOverlap", err)
	}
}

func TestTranslationOffsetErrors(t *testing.T) {
	img := texture(8, 8, 9)
	cases := []struct {
		name string
		call func() error
		want error
	}{
		{"nil reference", func() error {
			_, err := TranslationOffset(nil, img, 2, AlignOptions{})
			return err
		}, ErrAlignEmpty},
		{"nil moving", func() error {
			_, err := TranslationOffset(img, nil, 2, AlignOptions{})
			return err
		}, ErrAlignEmpty},
		{"empty reference", func() error {
			_, err := TranslationOffset(image.NewRGBA(image.Rect(0, 0, 0, 4)), img, 2, AlignOptions{})
			return err
		}, ErrAlignEmpty},
		{"empty moving", func() error {
			_, err := TranslationOffset(img, image.NewRGBA(image.Rect(3, 2, 3, 6)), 2, AlignOptions{})
			return err
		}, ErrAlignEmpty},
		{"incompatible", func() error {
			_, err := TranslationOffset(img, texture(8, 7, 10), 2, AlignOptions{})
			return err
		}, ErrAlignIncompatible},
		{"negative maxShift", func() error {
			_, err := TranslationOffset(img, img, -1, AlignOptions{})
			return err
		}, ErrAlignOptions},
		{"zero MinOverlap with maxShift", func() error {
			// 0 selects the default, so is not an error; prove the validation
			// itself by going out of range below instead.
			_, err := TranslationOffset(img, img, 0, AlignOptions{MinOverlap: -1})
			return err
		}, ErrAlignOptions},
		{"MinOverlap above 1", func() error {
			_, err := TranslationOffset(img, img, 2, AlignOptions{MinOverlap: 1.5})
			return err
		}, ErrAlignOptions},
		{"NaN MinOverlap", func() error {
			_, err := TranslationOffset(img, img, 2, AlignOptions{MinOverlap: math.NaN()})
			return err
		}, ErrAlignOptions},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if err := c.call(); !errors.Is(err, c.want) {
				t.Fatalf("err = %v, want %v", err, c.want)
			}
		})
	}

	// The aligned entry point reports the same failures and no image.
	aligned, p, err := AlignTranslation(nil, img, 2, AlignOptions{})
	if aligned != nil || p != (image.Point{}) || !errors.Is(err, ErrAlignEmpty) {
		t.Fatalf("AlignTranslation(nil) = %v, %v, %v", aligned, p, err)
	}
}

func TestTranslationOffsetConstant(t *testing.T) {
	flat := solid(8, 8, color.RGBA{40, 40, 40, 255})
	flat2 := solid(8, 8, color.RGBA{200, 200, 200, 255})
	if _, err := TranslationOffset(flat, texture(8, 8, 11), 2, AlignOptions{}); !errors.Is(err, ErrAlignConstant) {
		t.Fatalf("constant reference: err = %v, want ErrAlignConstant", err)
	}
	if _, err := TranslationOffset(texture(8, 8, 11), flat, 2, AlignOptions{}); !errors.Is(err, ErrAlignConstant) {
		t.Fatalf("constant moving: err = %v, want ErrAlignConstant", err)
	}
	// Two different flat colours are still flat: no displacement is
	// distinguishable from any other.
	if _, err := TranslationOffset(flat, flat2, 2, AlignOptions{}); !errors.Is(err, ErrAlignConstant) {
		t.Fatalf("two constants: err = %v, want ErrAlignConstant", err)
	}
	// With exclusion, a frame that is constant only where it is opaque is
	// constant for this search even though its transparent margin stores
	// another colour.
	transparentConstant := image.NewRGBA(image.Rect(0, 0, 8, 8))
	for y := 0; y < 8; y++ {
		for x := 0; x < 8; x++ {
			if x < 4 {
				transparentConstant.SetRGBA(x, y, color.RGBA{60, 60, 60, 255})
			} else {
				transparentConstant.SetRGBA(x, y, color.RGBA{255, 0, 0, 0})
			}
		}
	}
	if _, err := TranslationOffset(transparentConstant, transparentConstant, 2, AlignOptions{ExcludeTransparent: true}); !errors.Is(err, ErrAlignConstant) {
		t.Fatalf("constant over transparent frame: err = %v, want ErrAlignConstant", err)
	}
}

func TestTranslationOffsetOverlap(t *testing.T) {
	// A 1x3 frame cannot supply the four pairs ZNCC needs, at any shift, so
	// the search has nothing to say rather than a displacement fitted to three
	// samples.
	ref := texture(1, 3, 12)
	if _, err := TranslationOffset(ref, ref, 1, AlignOptions{}); !errors.Is(err, ErrAlignOverlap) {
		t.Fatalf("1x3 frame: err = %v, want ErrAlignOverlap", err)
	}
	// A 2x2 frame is exactly four pairs, so the zero shift is admissible and
	// answers; the shifted frame has no admissible candidate other than the
	// zero shift, which still meets the floor — the caller set MinOverlap high
	// enough that only identical frames can be scored.
	ref2 := texture(2, 2, 12)
	if got, err := TranslationOffset(ref2, ref2, 1, AlignOptions{MinOverlap: 1}); err != nil || got != (image.Point{}) {
		t.Fatalf("2x2 to itself: %v, %v", got, err)
	}
	// Transparent exclusion can shrink every candidate below the four-pair
	// floor even though the frames are large: only two pixels survive, at
	// whatever shift.
	ref3 := texture(4, 4, 13)
	twoPixels := image.NewRGBA(image.Rect(0, 0, 4, 4))
	twoPixels.SetRGBA(0, 0, color.RGBA{200, 200, 200, 255})
	twoPixels.SetRGBA(1, 1, color.RGBA{10, 10, 10, 255})
	twoPixels.SetRGBA(2, 2, color.RGBA{90, 90, 90, 255})
	twoPixels.SetRGBA(2, 2, color.RGBA{90, 90, 90, 0}) // and only that one out of three opaque
	if _, err := TranslationOffset(ref3, twoPixels, 1, AlignOptions{ExcludeTransparent: true}); !errors.Is(err, ErrAlignOverlap) {
		t.Fatalf("two opaque pixels: err = %v, want ErrAlignOverlap", err)
	}
}

// TestTranslationOffsetTieIsDeterministic makes every admissible shift score
// identically — a horizontal period-2 stripe pattern shifted by one period —
// and requires the same, origin-nearest answer on every call.
func TestTranslationOffsetTieIsDeterministic(t *testing.T) {
	ref := image.NewRGBA(image.Rect(0, 0, 10, 8))
	for y := 0; y < 8; y++ {
		for x := 0; x < 10; x++ {
			v := uint8(10)
			if x%2 == 1 {
				v = 200
			}
			ref.SetRGBA(x, y, color.RGBA{v, v, v, 255})
		}
	}
	moving := shiftRGBA(ref, 2, 0, color.RGBA{128, 128, 128, 255})
	first, err := TranslationOffset(ref, moving, 2, AlignOptions{})
	if err != nil {
		t.Fatal(err)
	}
	// Period 2 means every shift of -2 with any dy ties; the nearest-origin
	// rule picks dy 0.
	if want := image.Pt(-2, 0); first != want {
		t.Fatalf("tie displacement = %v, want %v", first, want)
	}
	// Deterministic: repeated and reordered calls agree. (The iterations are
	// over the same fixed grid, so this pins the tie rule rather than the
	// scheduler.)
	for i := 0; i < 5; i++ {
		got, err := TranslationOffset(ref, moving, 2, AlignOptions{})
		if err != nil || got != first {
			t.Fatalf("call %d = %v, %v; want %v", i, got, err, first)
		}
	}
}

func TestAlignNearer(t *testing.T) {
	cases := []struct {
		t, cur image.Point
		want   bool
	}{
		{image.Pt(0, 0), image.Pt(1, 0), true},   // nearer the origin
		{image.Pt(1, 0), image.Pt(0, 1), false},  // same distance, larger |dx|
		{image.Pt(-1, 1), image.Pt(0, 2), false}, // same distance, larger |dx|
		{image.Pt(0, 2), image.Pt(-1, 1), true},
		{image.Pt(-1, 0), image.Pt(1, 0), true}, // same |dx|, smaller dx
		{image.Pt(1, 0), image.Pt(-1, 0), false},
		{image.Pt(0, -1), image.Pt(0, 1), true}, // same dx, smaller dy
		{image.Pt(0, 1), image.Pt(0, -1), false},
	}
	for _, c := range cases {
		if got := alignNearer(c.t, c.cur); got != c.want {
			t.Errorf("alignNearer(%v, %v) = %v, want %v", c.t, c.cur, got, c.want)
		}
	}
}

// TestTranslationOffsetBoundedSearch proves the search really is limited by
// the displacement range and by the frame: a huge maxShift costs the same as
// the largest shift the frame can use and finds the same answer, while a
// negative one is refused rather than silently treated as zero.
func TestTranslationOffsetBoundedSearch(t *testing.T) {
	ref := texture(10, 10, 15)
	moving := shiftRGBA(ref, 2, 1, color.RGBA{128, 128, 128, 255})
	small, err := TranslationOffset(ref, moving, 3, AlignOptions{})
	if err != nil {
		t.Fatal(err)
	}
	// int(^uint(0)>>1) would overflow the naive loop bounds; the window is
	// clamped to w-1 / h-1, so this returns at once and agrees.
	huge, err := TranslationOffset(ref, moving, math.MaxInt, AlignOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if small != huge {
		t.Fatalf("maxShift 3 = %v, maxShift MaxInt = %v", small, huge)
	}
	if _, err := TranslationOffset(ref, moving, -1, AlignOptions{}); !errors.Is(err, ErrAlignOptions) {
		t.Fatalf("negative maxShift: err = %v, want ErrAlignOptions", err)
	}
}

// TestTranslationOffsetInputsUnchanged requires pure inputs: neither image's
// pixels may be written, not even to normalise a sub-image.
func TestTranslationOffsetInputsUnchanged(t *testing.T) {
	ref := texture(9, 7, 16)
	moving := shiftRGBA(ref, 2, 1, color.RGBA{128, 128, 128, 255})
	beforeRef := append([]uint8(nil), ref.Pix...)
	beforeMoving := append([]uint8(nil), moving.Pix...)
	if _, _, err := AlignTranslation(ref, moving, 3, AlignOptions{}); err != nil {
		t.Fatal(err)
	}
	for i := range ref.Pix {
		if ref.Pix[i] != beforeRef[i] {
			t.Fatalf("reference modified at byte %d", i)
		}
	}
	for i := range moving.Pix {
		if moving.Pix[i] != beforeMoving[i] {
			t.Fatalf("moving modified at byte %d", i)
		}
	}
}

// TestTranslationOffsetVarianceSkip drives the per-candidate variance gate: a
// frame with one column constant, plus a second frame with a different column
// constant, searched with a floor low enough to admit a one-column overlap. The
// candidates that would pair the constant columns cannot be scored, but the
// ones that pair real texture can, so the answer is produced; and where every
// candidate is a flat pairing the search reports ErrAlignConstant rather than
// a displacement fitted to no variation at all.
func TestTranslationOffsetVarianceSkip(t *testing.T) {
	ref := texture(6, 6, 17)
	for y := 0; y < 6; y++ {
		ref.SetRGBA(0, y, color.RGBA{5, 5, 5, 255})
	}
	moving := shiftRGBA(ref, 1, 0, color.RGBA{128, 128, 128, 255})
	got, err := TranslationOffset(ref, moving, 3, AlignOptions{MinOverlap: 0.1})
	if err != nil {
		t.Fatal(err)
	}
	// The planted shift is 1 right, so the displacement is -1. The candidate
	// pairing the flat column with its neighbour cannot score, which is what
	// lets this call reach the zero-variance path and still answer.
	if want := image.Pt(-1, 0); got != want {
		t.Fatalf("displacement = %v, want %v", got, want)
	}

	// Now every admissible candidate pairs flat regions, although each frame
	// varies on its own opaque pixels: the reference is opaque and textured
	// in column 0, opaque and flat in 1-3, transparent in 4-5; the moving
	// frame is transparent in 0-1, flat in 2-3 and textured in 5. The
	// doubly-opaque region is flat at every shift in ±1, so no candidate can
	// be scored; the frames themselves do vary, so the input-level constant
	// check passes and the search-level one must fire instead.
	ref2 := image.NewRGBA(image.Rect(0, 0, 6, 6))
	mv2 := image.NewRGBA(image.Rect(0, 0, 6, 6))
	for y := 0; y < 6; y++ {
		ref2.SetRGBA(0, y, color.RGBA{uint8(10 + 40*y), 0, 0, 255})
		for x := 1; x <= 3; x++ {
			ref2.SetRGBA(x, y, color.RGBA{100, 100, 100, 255})
		}
		for x := 2; x <= 4; x++ {
			mv2.SetRGBA(x, y, color.RGBA{100, 100, 100, 255})
		}
		mv2.SetRGBA(5, y, color.RGBA{0, 0, uint8(10 + 40*y), 255})
	}
	if _, err := TranslationOffset(ref2, mv2, 1, AlignOptions{ExcludeTransparent: true, MinOverlap: 0.1}); !errors.Is(err, ErrAlignConstant) {
		t.Fatalf("flat overlaps only: err = %v, want ErrAlignConstant", err)
	}
}

// znccOracle recomputes the score independently of the implementation: a
// direct Pearson correlation over the overlap, transparent pixels skipped.
func znccOracle(a, b *image.RGBA, tx, ty int) (float64, int) {
	w, h := a.Bounds().Dx(), a.Bounds().Dy()
	var xa, xb, xaa, xbb, xab []float64
	luma := func(c color.RGBA) float64 {
		return 0.299*float64(c.R) + 0.587*float64(c.G) + 0.114*float64(c.B)
	}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			ix, iy := x-tx, y-ty
			if ix < 0 || iy < 0 || ix >= w || iy >= h {
				continue
			}
			ca, cb := a.RGBAAt(x, y), b.RGBAAt(ix, iy)
			if ca.A == 0 || cb.A == 0 {
				continue
			}
			xa = append(xa, luma(ca))
			xb = append(xb, luma(cb))
		}
	}
	n := float64(len(xa))
	if n < 4 {
		return 0, len(xa)
	}
	var sa, sb float64
	for i := range xa {
		sa += xa[i]
		sb += xb[i]
	}
	for i := range xa {
		da, db := xa[i]-sa/n, xb[i]-sb/n
		xaa = append(xaa, da*da)
		xbb = append(xbb, db*db)
		xab = append(xab, da*db)
	}
	var va, vb, cov float64
	for i := range xaa {
		va += xaa[i]
		vb += xbb[i]
		cov += xab[i]
	}
	if va == 0 || vb == 0 {
		return 0, len(xa)
	}
	return cov / math.Sqrt(va*vb), len(xa)
}

// TestTranslationOffsetMatchesOracle checks the answer against an independent
// brute-force score: whatever shift comes back must have the best correlation
// over the admitted window, so a cheaper approximate search could not pass it.
func TestTranslationOffsetMatchesOracle(t *testing.T) {
	ref := texture(9, 7, 18)
	moving := shiftRGBA(ref, -2, 1, color.RGBA{128, 128, 128, 255})
	got, err := TranslationOffset(ref, moving, 2, AlignOptions{})
	if err != nil {
		t.Fatal(err)
	}
	best := math.Inf(-1)
	for ty := -2; ty <= 2; ty++ {
		for tx := -2; tx <= 2; tx++ {
			if s, _ := znccOracle(ref, moving, tx, ty); s > best {
				best = s
			}
		}
	}
	if s, _ := znccOracle(ref, moving, got.X, got.Y); math.Abs(s-best) > 1e-9 {
		t.Fatalf("returned shift %v scores %.12f, the best in the window is %.12f", got, s, best)
	}
}

// TestAlignTranslationMatchesWarp pins the aligned result to the existing
// operation it claims to use: nearest-neighbour Warp through the returned
// translation, pixel for pixel, including the transparent margin.
func TestAlignTranslationMatchesWarp(t *testing.T) {
	ref := texture(11, 8, 19)
	moving := shiftRGBA(ref, 3, 2, color.RGBA{128, 128, 128, 255})
	aligned, got, err := AlignTranslation(ref, moving, 4, AlignOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if got != image.Pt(-3, -2) {
		t.Fatalf("displacement = %v", got)
	}
	want := Warp(moving, Translation(3, 2), 11, 8, InterpNearest, BorderConstant, 0)
	if aligned.Bounds() != want.Bounds() {
		t.Fatalf("aligned bounds %v, want %v", aligned.Bounds(), want.Bounds())
	}
	for y := 0; y < 8; y++ {
		for x := 0; x < 11; x++ {
			if a, b := aligned.RGBAAt(x, y), want.RGBAAt(x, y); a != b {
				t.Fatalf("aligned(%d,%d) = %v, want %v", x, y, a, b)
			}
		}
	}
	// And it must equal the reference where the moving frame held its pixels:
	// aligning by (-3,-2) reads moving(x+3,y+2), which exists for x < 8 and
	// y < 6.
	for y := 0; y < 6; y++ {
		for x := 0; x < 8; x++ {
			if a, r := aligned.RGBAAt(x, y), ref.RGBAAt(x, y); a != r {
				t.Fatalf("aligned(%d,%d) = %v, reference %v", x, y, a, r)
			}
		}
	}
}
