package ops

import (
	"image"
	"image/color"
	"testing"
)

// greyRow builds a w-wide, 1-tall RGBA image whose pixels take the given grey
// levels, all opaque.
func greyRow(levels ...uint8) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, len(levels), 1))
	for x, y := range levels {
		img.SetRGBA(x, 0, color.RGBA{y, y, y, 255})
	}
	return img
}

// TestMatchHistogramSpecExample is the required hand-computed case: source
// grey levels [0,128,255], reference [0,200,255], equal frequencies. The CDFs
// are both 1/3, 2/3, 1, so the middle grey must become 200 while the ends
// stay 0 and 255.
func TestMatchHistogramSpecExample(t *testing.T) {
	src := greyRow(0, 128, 255)
	ref := greyRow(0, 200, 255)
	out := MatchHistogram(src, ref)
	want := []color.RGBA{
		{0, 0, 0, 255},
		{200, 200, 200, 255},
		{255, 255, 255, 255},
	}
	for x, w := range want {
		if got := px(out, x, 0); got != w {
			t.Fatalf("level %d -> %v, want %v", x, got, w)
		}
	}
}

// TestMatchHistogramOutputGeometryAndUntouchedInputs checks the contract on
// dimensions, bounds, and input immutability, including a reference with a
// different size and a non-origin bounds.
func TestMatchHistogramOutputGeometryAndUntouchedInputs(t *testing.T) {
	src := image.NewRGBA(image.Rect(0, 0, 4, 3))
	for i := range src.Pix {
		src.Pix[i] = uint8(i*7 + 1)
	}
	srcCP := append([]uint8(nil), src.Pix...)
	// Smaller reference, anchored away from the origin: size must not matter.
	ref := image.NewRGBA(image.Rect(2, 5, 5, 7))
	for i := range ref.Pix {
		ref.Pix[i] = uint8(i*13 + 9)
	}
	refCP := append([]uint8(nil), ref.Pix...)

	out := MatchHistogram(src, ref)
	if b := out.Bounds(); b != src.Bounds() {
		t.Fatalf("output bounds %v, want source bounds %v", b, src.Bounds())
	}
	if len(out.Pix) != len(src.Pix) {
		t.Fatalf("output has %d bytes, want %d", len(out.Pix), len(src.Pix))
	}
	if out == src {
		t.Fatalf("expected a freshly allocated image, got the source pointer")
	}
	for i, v := range srcCP {
		if src.Pix[i] != v {
			t.Fatalf("source mutated at byte %d", i)
		}
	}
	for i, v := range refCP {
		if ref.Pix[i] != v {
			t.Fatalf("reference mutated at byte %d", i)
		}
	}
}

// TestMatchHistogramTransparentPixelsAreInert verifies both halves of the
// transparency rule: transparent pixels do not enter the statistics (a hidden
// bright population must not shift the mapping), and their colour bytes are
// copied through untouched.
func TestMatchHistogramTransparentPixelsAreInert(t *testing.T) {
	// One opaque mid-grey pixel plus hidden bright pixels. With the hidden
	// pixels ignored, the visible source is constant at 128 and must map onto
	// the reference's only visible level, 60.
	src := image.NewRGBA(image.Rect(0, 0, 3, 1))
	src.SetRGBA(0, 0, color.RGBA{128, 128, 128, 255})
	src.SetRGBA(1, 0, color.RGBA{255, 255, 255, 0}) // hidden
	src.SetRGBA(2, 0, color.RGBA{200, 100, 50, 0})  // hidden, unusual colour
	ref := greyRow(60)

	out := MatchHistogram(src, ref)
	if got := px(out, 0, 0); got != (color.RGBA{60, 60, 60, 255}) {
		t.Fatalf("visible pixel -> %v, want {60,60,60,255}", got)
	}
	if got := px(out, 1, 0); got != (color.RGBA{255, 255, 255, 0}) {
		t.Fatalf("hidden white pixel -> %v, want unchanged", got)
	}
	if got := px(out, 2, 0); got != (color.RGBA{200, 100, 50, 0}) {
		t.Fatalf("hidden coloured pixel -> %v, want unchanged", got)
	}
}

// TestMatchHistogramPreservesHue checks the ratio application on a coloured
// pixel whose luminance is remapped by the three-level CDF table: the channel
// proportions scale together and the alpha survives. The colour is kept
// low-saturation (nearly grey) so no channel clips at the brightening ratio,
// letting the output reach its mapped luminance exactly.
func TestMatchHistogramPreservesHue(t *testing.T) {
	var cr, cg, cb uint8 = 60, 70, 80
	y := lumaOfK(cr, cg, cb) // the source's actual byte luminance
	// Three source levels (0, y, 255) and three reference levels (0, 200, 255),
	// one pixel each: equal-frequency CDFs map the middle level y -> 200.
	src := image.NewRGBA(image.Rect(0, 0, 3, 1))
	src.SetRGBA(0, 0, color.RGBA{0, 0, 0, 255})
	src.SetRGBA(1, 0, color.RGBA{cr, cg, cb, 200})
	src.SetRGBA(2, 0, color.RGBA{255, 255, 255, 255})
	// The middle source pixel must itself sit at luminance y; guard against a
	// rounding surprise in the hand-picked channels.
	if lumaOfK(cr, cg, cb) != y {
		t.Fatal("test setup: unstable luminance")
	}
	ref := greyRow(0, 200, 255)

	out := MatchHistogram(src, ref)
	got := px(out, 1, 0)
	if got.A != 200 {
		t.Fatalf("alpha changed: %d, want 200", got.A)
	}
	// The pixel brightens and keeps its R < G < B ordering (the hue direction).
	if !(got.R > cr && got.G > cg && got.B > cb) {
		t.Fatalf("pixel did not brighten: %v from {%d,%d,%d}", got, cr, cg, cb)
	}
	if !(got.R < got.G && got.G < got.B) {
		t.Fatalf("channel order (hue) changed: %v from {%d,%d,%d}", got, cr, cg, cb)
	}
	// With no channel clipped, the achieved luminance is the mapped level 200.
	if l := lumaOfK(got.R, got.G, got.B); l != 200 {
		t.Fatalf("output luminance %d, want mapped 200 (pixel %v)", l, got)
	}
	// Each channel follows the common ratio 200/y within one byte of rounding.
	scale := 200.0 / float64(y)
	for i, pair := range [][2]uint8{{cr, got.R}, {cg, got.G}, {cb, got.B}} {
		want := lumaOfKclamp(float64(pair[0]) * scale)
		if absDiff(pair[1], want) > 1 {
			t.Fatalf("channel %d = %d, want ~%d (scale %v, y %d)", i, pair[1], want, scale, y)
		}
	}
}

// lumaOfKclamp rounds and clamps a scaled channel value to a byte, matching
// kernels.ClampByte.
func lumaOfKclamp(v float64) uint8 {
	if v <= 0 {
		return 0
	}
	if v >= 255 {
		return 255
	}
	return uint8(v + 0.5)
}

// lumaOfK mirrors the kernels' Rec. 601 byte luminance for test assertions.
func lumaOfK(r, g, b uint8) uint8 {
	y := 0.299*float64(r) + 0.587*float64(g) + 0.114*float64(b)
	if y <= 0 {
		return 0
	}
	if y >= 255 {
		return 255
	}
	return uint8(y + 0.5)
}

// TestMatchHistogramDegenerateInputs covers the empty image and the
// fully-transparent image: no target can be defined, so visible colours are
// returned unchanged and the result keeps the source geometry.
func TestMatchHistogramDegenerateInputs(t *testing.T) {
	empty := image.NewRGBA(image.Rect(0, 0, 0, 0))
	if got := MatchHistogram(empty, greyRow(10)); got.Bounds() != empty.Bounds() || len(got.Pix) != 0 {
		t.Fatalf("empty source did not round-trip an empty image: %v", got.Bounds())
	}

	allClear := image.NewRGBA(image.Rect(0, 0, 2, 2))
	allClear.SetRGBA(0, 0, color.RGBA{123, 45, 67, 0})
	clearCP := append([]uint8(nil), allClear.Pix...)
	out := MatchHistogram(allClear, greyRow(0, 255))
	for i, v := range clearCP {
		if out.Pix[i] != v {
			t.Fatalf("all-transparent source changed at byte %d: %d != %d", i, out.Pix[i], v)
		}
	}

	// A reference with no visible pixels likewise leaves the source unchanged.
	opaque := solid(2, 1, color.RGBA{90, 110, 130, 255})
	opaqueCP := append([]uint8(nil), opaque.Pix...)
	clearRef := image.NewRGBA(image.Rect(0, 0, 1, 1))
	clearRef.SetRGBA(0, 0, color.RGBA{0, 0, 0, 0})
	out2 := MatchHistogram(opaque, clearRef)
	for i, v := range opaqueCP {
		if out2.Pix[i] != v {
			t.Fatalf("invisible reference changed source at byte %d", i)
		}
	}
}

// TestMatchHistogramConstantSource checks repeated grey levels collapse onto
// the reference's single level, including a constant reference whose level
// sits below the source's.
func TestMatchHistogramConstantSource(t *testing.T) {
	src := solid(4, 2, color.RGBA{150, 150, 150, 255})
	ref := solid(3, 3, color.RGBA{40, 40, 40, 255})
	out := MatchHistogram(src, ref)
	for y := 0; y < 2; y++ {
		for x := 0; x < 4; x++ {
			if got := px(out, x, y); got != (color.RGBA{40, 40, 40, 255}) {
				t.Fatalf("constant source at (%d,%d) -> %v, want {40,40,40,255}", x, y, got)
			}
		}
	}
}

// TestMatchHistogramDeterministicAndMonotone proves repeatability on a
// many-level image and that the induced grey mapping never reverses order.
func TestMatchHistogramDeterministicAndMonotone(t *testing.T) {
	src := greyRow(10, 20, 40, 80, 120, 160, 200, 240)
	ref := greyRow(0, 15, 60, 90, 140, 180, 220, 255)
	first := MatchHistogram(src, ref)
	second := MatchHistogram(src, ref)
	for i := range first.Pix {
		if first.Pix[i] != second.Pix[i] {
			t.Fatalf("repeated run differs at byte %d", i)
		}
	}
	// Grey inputs stay grey; their mapped levels must be non-decreasing.
	prev := -1
	for x := 0; x < 8; x++ {
		v := int(px(first, x, 0).R)
		if v < prev {
			t.Fatalf("mapped levels not monotone at x=%d: %d < %d", x, v, prev)
		}
		prev = v
	}
}

// TestMatchHistogramTieResolution uses equal source and reference counts so
// cumulative probabilities tie exactly: the smallest reference level reaching
// each CDF point must be chosen, deterministically.
func TestMatchHistogramTieResolution(t *testing.T) {
	// Two source levels, two reference levels, one pixel each.
	src := greyRow(0, 200)
	ref := greyRow(100, 200)
	out := MatchHistogram(src, ref)
	// CDF at source 0 is 1/2; smallest reference level with CDF >= 1/2 is 100.
	if got := px(out, 0, 0); got.R != 100 {
		t.Fatalf("tie at 1/2 resolved to %d, want 100", got.R)
	}
	if got := px(out, 1, 0); got.R != 200 {
		t.Fatalf("second level -> %d, want 200", got.R)
	}
	// Repeated call must be identical.
	if again := MatchHistogram(src, ref); !rgbaEqual(again, out) {
		t.Fatal("tie handling not reproducible")
	}
}

func rgbaEqual(a, b *image.RGBA) bool {
	if len(a.Pix) != len(b.Pix) {
		return false
	}
	for i := range a.Pix {
		if a.Pix[i] != b.Pix[i] {
			return false
		}
	}
	return true
}

// TestMatchHistogramDoesNotMutateInput joins the colour-op immutability
// convention exercised by the other colour operations.
func TestMatchHistogramDoesNotMutateInput(t *testing.T) {
	src := distinct(4, 4)
	ref := solid(4, 4, color.RGBA{70, 90, 110, 255})
	cp := make([]uint8, len(src.Pix))
	copy(cp, src.Pix)
	_ = MatchHistogram(src, ref)
	for i := range cp {
		if src.Pix[i] != cp[i] {
			t.Fatalf("MatchHistogram mutated input at byte %d", i)
		}
	}
}
