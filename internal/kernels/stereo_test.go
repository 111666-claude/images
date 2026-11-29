package kernels

import "testing"

// TestRGBACost pins the three cases of the matching cost: two transparent
// samples agree at no cost, exactly one transparent sample is maximally
// different, and two visible samples cost the sum of absolute channel
// differences (alpha included). The transparent cases are what make a hole in
// a cut-out impossible to fill from the colour behind it.
func TestRGBACost(t *testing.T) {
	px := func(r, g, b, a uint8) []uint8 { return []uint8{r, g, b, a} }
	cases := []struct {
		name string
		a, b []uint8
		want int64
	}{
		{"both-transparent", px(10, 20, 30, 0), px(200, 100, 50, 0), 0},
		{"left-transparent", px(0, 0, 0, 0), px(1, 2, 3, 255), 4 * 255},
		{"right-transparent", px(9, 8, 7, 255), px(0, 0, 0, 0), 4 * 255},
		{"identical", px(4, 5, 6, 255), px(4, 5, 6, 255), 0},
		{"diff", px(10, 20, 30, 200), px(1, 25, 255, 100), 9 + 5 + 225 + 100},
		{"a-greater", px(50, 0, 0, 255), px(10, 0, 0, 255), 40},
		{"b-greater", px(10, 0, 0, 255), px(50, 0, 0, 255), 40},
	}
	for _, c := range cases {
		if got := rgbaCost(c.a, c.b, 0, 0); got != c.want {
			t.Fatalf("%s: rgbaCost = %d, want %d", c.name, got, c.want)
		}
	}
}

// TestDisparityZeroMax covers the degenerate search that considers only the
// zero shift, which is the one case where the summed-area table's negative
// pre-sum branch can still be exercised with a clamped-out candidate.
func TestDisparityZeroMax(t *testing.T) {
	const w, h = 4, 3
	left := make([]uint8, w*h*4)
	right := make([]uint8, w*h*4)
	for i := range left {
		left[i] = uint8(i)
		right[i] = uint8(i)
	}
	dst := make([]int, w*h)
	valid := make([]bool, w*h)
	Disparity(dst, valid, left, right, w, h, 0, 3)
	// With identical images every shift costs zero; ties go to disparity 0, so
	// the interior is valid at 0.
	if !valid[1*w+1] || dst[1*w+1] != 0 {
		t.Fatalf("interior = %d/%v, want 0/true", dst[1*w+1], valid[1*w+1])
	}
}
