package kernels

import "testing"

// lumaOf computes the Rec. 601 luminance byte the same way the kernels do, so
// the tests express expected grey levels without re-deriving the rounding.
func lumaOf(r, g, b uint8) uint8 {
	return ClampByte(0.299*float64(r) + 0.587*float64(g) + 0.114*float64(b))
}

// TestLumaHistogramSkipsTransparent checks that fully transparent pixels
// contribute neither a bin nor to the visible count, while opaque and
// semi-transparent pixels do.
func TestLumaHistogramSkipsTransparent(t *testing.T) {
	src := []uint8{
		10, 20, 30, 255, // visible, dark
		40, 50, 60, 0, // fully transparent: ignored
		70, 80, 90, 128, // semi-transparent: visible
		10, 20, 30, 0, // fully transparent: ignored
	}
	hist, n := LumaHistogram(src)
	if n != 2 {
		t.Fatalf("visible count = %d, want 2", n)
	}
	sum := 0
	for _, c := range hist {
		sum += c
	}
	if sum != 2 {
		t.Fatalf("histogram totals %d samples, want 2", sum)
	}
	if hist[lumaOf(10, 20, 30)] != 1 || hist[lumaOf(70, 80, 90)] != 1 {
		t.Fatalf("visible pixels landed in the wrong bins: %v", hist)
	}
}

// TestLumaHistogramEmpty covers the zero-pixel input that starts the
// all-transparent / empty fallback path with visible == 0.
func TestLumaHistogramEmpty(t *testing.T) {
	hist, n := LumaHistogram(nil)
	if n != 0 {
		t.Fatalf("nil slice visible count = %d, want 0", n)
	}
	for _, c := range hist {
		if c != 0 {
			t.Fatalf("nil slice produced a non-empty histogram: %v", hist)
		}
	}
}

// TestLumaCDFMappingSpecExample is the hand-computed specification case:
// source grey levels [0, 128, 255] and reference levels [0, 200, 255], each
// with equal frequency. Both CDFs are 1/3, 2/3, 1, so the inverse-CDF table
// must send 0 -> 0, 128 -> 200, 255 -> 255.
func TestLumaCDFMappingSpecExample(t *testing.T) {
	var src, ref [256]int
	src[0], src[128], src[255] = 1, 1, 1
	ref[0], ref[200], ref[255] = 1, 1, 1
	m := LumaCDFMapping(src, ref, 3, 3)
	if m[0] != 0 || m[128] != 200 || m[255] != 255 {
		t.Fatalf("spec mapping = {0:%d,128:%d,255:%d}, want {0:0,128:200,255:255}",
			m[0], m[128], m[255])
	}
}

// TestLumaCDFMappingZeroBinsStayFlat checks that source levels with a zero
// count hold the previous target instead of advancing the reference pointer,
// and that the whole table stays monotone non-decreasing.
func TestLumaCDFMappingZeroBinsStayFlat(t *testing.T) {
	var src, ref [256]int
	src[10], src[200] = 2, 3
	ref[5], ref[150], ref[255] = 1, 2, 2
	m := LumaCDFMapping(src, ref, 5, 5)
	// Levels below the first populated source bin have no predecessor: they
	// stay at the zero value of the table.
	for s := 0; s < 10; s++ {
		if m[s] != 0 {
			t.Fatalf("empty leading bin %d mapped to %d, want 0", s, m[s])
		}
	}
	// An empty bin between two populated ones copies the previous target.
	for s := 11; s < 200; s++ {
		if m[s] != m[10] {
			t.Fatalf("empty interior bin %d mapped to %d, want held %d", s, m[s], m[10])
		}
	}
	for s := 1; s < 256; s++ {
		if m[s] < m[s-1] {
			t.Fatalf("mapping not monotone at %d: %d < %d", s, m[s], m[s-1])
		}
	}
}

// TestLumaCDFMappingTiePicksSmallestLevel exercises an exact
// cumulative-probability tie. Source levels 0 and 200 each hold one of two
// pixels (CDF 1/2 at level 0); reference levels 100 and 200 each hold one of
// two (CDF 1/2 at level 100). The tie at 1/2 must resolve to the smallest
// reference level reaching it, i.e. 100, not 200.
func TestLumaCDFMappingTiePicksSmallestLevel(t *testing.T) {
	var src, ref [256]int
	src[0], src[200] = 1, 1
	ref[100], ref[200] = 1, 1
	m := LumaCDFMapping(src, ref, 2, 2)
	if m[0] != 100 {
		t.Fatalf("tie resolved to %d, want smallest level 100", m[0])
	}
	if m[200] != 200 {
		t.Fatalf("second level mapped to %d, want 200", m[200])
	}
}

// TestLumaCDFMappingConstant covers the constant-image / repeated-grey-level
// case: every visible pixel at one level maps to the single populated
// reference level (a constant reference is the strongest form of the case).
func TestLumaCDFMappingConstant(t *testing.T) {
	var src, ref [256]int
	src[77] = 16
	ref[42] = 9
	m := LumaCDFMapping(src, ref, 16, 9)
	if m[77] != 42 {
		t.Fatalf("constant map = %d, want 42", m[77])
	}
}

// TestMatchLuminanceScalesColourAndKeepsAlpha verifies the hue-preserving
// ratio application, the black-pixel special case, and transparent-pixel
// passthrough in one constructed image.
func TestMatchLuminanceScalesColourAndKeepsAlpha(t *testing.T) {
	m := identityLuma()
	m[0] = 30 // black becomes neutral grey 30
	// The coloured pixel's byte luminance y maps to m[y]; derive y the same
	// way the kernel does and express the expected channels from that ratio,
	// rather than assuming a round luminance.
	var cr, cg, cb uint8 = 50, 100, 150
	y := lumaOf(cr, cg, cb)
	m[y] = 200
	src := []uint8{
		0, 0, 0, 255, // black: special-cased to neutral (30,30,30)
		cr, cg, cb, 200, // visible: scaled by 200/y, alpha kept
		9, 9, 9, 0, // fully transparent: copied byte-for-byte
	}
	dst := make([]uint8, len(src))
	MatchLuminance(dst, src, m)
	if dst[0] != 30 || dst[1] != 30 || dst[2] != 30 || dst[3] != 255 {
		t.Fatalf("black pixel -> %v, want {30,30,30,255}", dst[:4])
	}
	scale := 200.0 / float64(y)
	want := [3]uint8{ClampByte(float64(cr) * scale), ClampByte(float64(cg) * scale), ClampByte(float64(cb) * scale)}
	for k, v := range want {
		if dst[4+k] != v {
			t.Fatalf("coloured pixel channel %d = %d, want %d (full dst %v)", k, dst[4+k], v, dst)
		}
	}
	if dst[7] != 200 {
		t.Fatalf("alpha = %d, want 200", dst[7])
	}
	if dst[8] != 9 || dst[9] != 9 || dst[10] != 9 || dst[11] != 0 {
		t.Fatalf("transparent pixel -> %v, want unchanged {9,9,9,0}", dst[8:12])
	}
}

// TestMatchLuminanceClampsChannels covers the ClampByte saturation branch when
// the ratio would push a channel past 255.
func TestMatchLuminanceClampsChannels(t *testing.T) {
	m := identityLuma()
	y := lumaOf(200, 200, 200) // 200
	m[y] = 255                 // 1.275x: every channel would exceed 255
	src := []uint8{200, 200, 200, 255}
	dst := make([]uint8, 4)
	MatchLuminance(dst, src, m)
	if dst[0] != 255 || dst[1] != 255 || dst[2] != 255 || dst[3] != 255 {
		t.Fatalf("unsaturated channels not clamped: %v", dst)
	}
}

// TestMatchLuminanceHistogramIdentityFallbacks covers both branches that
// leave the colour channels unchanged: no visible source pixels and no
// visible reference pixels.
func TestMatchLuminanceHistogramIdentityFallbacks(t *testing.T) {
	opaque := []uint8{10, 20, 30, 255, 40, 50, 60, 255}
	transparent := []uint8{10, 20, 30, 0, 40, 50, 60, 0}
	cases := []struct {
		name string
		src  []uint8
		ref  []uint8
	}{
		{"all-transparent source", transparent, opaque},
		{"empty source", nil, opaque},
		{"all-transparent reference", opaque, transparent},
		{"empty reference", opaque, nil},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			dst := make([]uint8, len(c.src))
			MatchLuminanceHistogram(dst, c.src, c.ref)
			for i, v := range c.src {
				if dst[i] != v {
					t.Fatalf("%s: byte %d = %d, want unchanged %d", c.name, i, dst[i], v)
				}
			}
		})
	}
}

// TestMatchLuminanceHistogramEndToEnd runs the spec grey-level example through
// the full histogram->CDF->application path and checks the three mapped tones.
func TestMatchLuminanceHistogramEndToEnd(t *testing.T) {
	src := []uint8{
		0, 0, 0, 255,
		128, 128, 128, 255,
		255, 255, 255, 255,
	}
	ref := []uint8{
		0, 0, 0, 255,
		200, 200, 200, 255,
		255, 255, 255, 255,
	}
	dst := make([]uint8, len(src))
	MatchLuminanceHistogram(dst, src, ref)
	want := []uint8{
		0, 0, 0, 255,
		200, 200, 200, 255,
		255, 255, 255, 255,
	}
	for i, v := range want {
		if dst[i] != v {
			t.Fatalf("byte %d = %d, want %d (full dst %v)", i, dst[i], v, dst)
		}
	}
}
