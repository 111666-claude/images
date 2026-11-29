package kernels

// Horizontal block matching for a rectified stereo pair.
//
// The two cameras of a rectified pair are aligned: a scene point has the same
// row in both images and differs only by a horizontal shift, its disparity. For
// a left image pixel (x, y) the matching right pixel is therefore (x-d, y) for
// the non-negative integer disparity d, and a near object has the larger d. One
// disparity per pixel -- rather than a single global registration -- is what
// retains an object's parallax relative to the background.
//
// The cost of a candidate d is the sum of absolute per-channel differences over
// a square window centred on the left pixel and on its candidate right pixel (a
// box-filtered SAD). Absolute differences are used rather than squared ones so
// a single clipped or specular pixel cannot dominate a window. Two fully
// transparent samples match at no cost -- there is nothing there to disagree
// about -- while a transparent/visible pair costs the maximum, so a hole is
// never filled with the colour behind it; alpha on visible samples is compared
// too, so an antialiased cut-out edge is aligned by coverage as well as colour.
// A fully transparent pixel is itself reported invalid: no surface is visible
// there to locate.
//
// The two directions are matched independently, and a left pixel survives only
// when the right pixel it chose also chose it back with the same disparity
// (left-right consistency). An occluded pixel has no partner in the other
// image, so its two preferences disagree and it is rejected; this is the
// standard cheap occlusion test for local stereo.
//
// Every comparison uses a window that lies wholly inside both images. Border
// pixels that cannot host such a window are reported invalid rather than
// clamped: clamp-to-edge addressing would invent a match the other camera may
// not even see, which in a depth map reads as foreground bleeding around the
// frame. No pixel outside either image is ever read.

// noMatch is greater than any window cost the callers can produce: a window
// cannot exceed the image, so the cost is at most width*height*4*255, far below
// 1<<62.
const noMatch = int64(1) << 62

// Disparity computes the disparity of a rectified left/right pair.
//
// dst and valid are row-major, width*height entries; they are fully
// overwritten. For every pixel dst receives its non-negative disparity in
// pixels (zero when invalid) and valid reports whether that disparity is
// trusted. A pixel is valid when a complete window fits around it in both
// images, it is opaque, and its left-to-right match agrees with the right-to-
// left match at the corresponding right pixel. Pixels rejected by that
// consistency check (occlusions, ambiguous texture), transparent pixels and
// border pixels are invalid.
//
// maxDisparity is capped at width-1, since a larger shift can never be
// supported by a window inside the image. Ties in the matching cost are broken
// towards the smallest disparity, so a flat or periodic region produces a
// deterministic value and the two directions break ties identically.
func Disparity(dst []int, valid []bool, left, right []uint8, width, height, maxDisparity, window int) {
	for i := range dst {
		dst[i] = 0
	}
	for i := range valid {
		valid[i] = false
	}
	half := window / 2
	if maxDisparity > width-1 {
		maxDisparity = width - 1
	}
	// Match left -> right (the right column is x-d) and right -> left (the
	// left column is x+d) independently, then keep only mutual agreements.
	leftDisp, leftValid := matchBlocks(left, right, width, height, maxDisparity, half, -1)
	rightDisp, rightValid := matchBlocks(right, left, width, height, maxDisparity, half, +1)
	for y := 0; y < height; y++ {
		base := y * width
		for x := 0; x < width; x++ {
			i := base + x
			if !leftValid[i] {
				continue
			}
			d := leftDisp[i]
			// The chosen window's centre in the other image is x-d and lies in
			// [0,width): matchBlocks refused any candidate whose window left
			// the image, so this index needs no further guard.
			j := base + x - d
			// rightValid can be false here even though the window pair fits,
			// because the right pixel may itself be transparent. The disparity
			// inequality is the occlusion/ambiguity test.
			if !rightValid[j] || rightDisp[j] != d {
				continue
			}
			dst[i] = d
			valid[i] = true
		}
	}
}

// matchBlocks computes a disparity map for one direction. ref is the image
// being matched (left, then right), other the one searched, and the candidate
// other column is x+sign*d. The returned disparity of a pixel is the d with the
// smallest window cost, ties going to the smallest d.
func matchBlocks(ref, other []uint8, width, height, maxDisparity, half, sign int) ([]int, []bool) {
	n := width * height
	disp := make([]int, n)
	valid := make([]bool, n)
	best := make([]int64, n)
	for i := range best {
		best[i] = noMatch
	}
	// diff holds the per-pixel cost at one disparity; pref is its summed-area
	// table, so a window cost is four table reads rather than a loop over the
	// window. Both are reused across disparities.
	diff := make([]int64, n)
	stride := width + 1
	pref := make([]int64, stride*(height+1))
	for d := 0; d <= maxDisparity; d++ {
		shift := sign * d
		for y := 0; y < height; y++ {
			base := y * width
			for x := 0; x < width; x++ {
				ox := x + shift
				if ox < 0 || ox >= width {
					diff[base+x] = 0
					continue
				}
				diff[base+x] = rgbaCost(ref, other, (base+x)*4, (base+ox)*4)
			}
		}
		// Row-wise summed-area table: pref[y+1][x+1] is the sum of diff over
		// [0,x] by [0,y]. The rolling row sum avoids a per-pixel diagonal read.
		for y := 0; y < height; y++ {
			base := y * width
			up := y * stride
			row := (y + 1) * stride
			var rowSum int64
			for x := 0; x < width; x++ {
				rowSum += diff[base+x]
				pref[row+x+1] = pref[up+x+1] + rowSum
			}
		}
		// Only windows lying wholly inside ref and other compete. These two
		// bounds are the sole guard against reading a pixel outside an image.
		for y := half; y+half < height; y++ {
			base := y * width
			for x := half; x+half < width; x++ {
				ox := x + shift
				if ox-half < 0 || ox+half >= width {
					continue
				}
				i := base + x
				sum := pref[(y+half+1)*stride+(x+half+1)] -
					pref[(y-half)*stride+(x+half+1)] -
					pref[(y+half+1)*stride+(x-half)] +
					pref[(y-half)*stride+(x-half)]
				if sum < best[i] {
					best[i] = sum
					disp[i] = d
					valid[i] = true
				}
			}
		}
	}
	// A transparent reference pixel has no visible surface, so it cannot carry
	// a trusted disparity whichever window happened to win. The maps are also
	// each other's consistency oracle, so this must be applied to both.
	for i := 0; i < n; i++ {
		if ref[i*4+3] == 0 {
			disp[i] = 0
			valid[i] = false
		}
	}
	return disp, valid
}

// rgbaCost is the absolute-difference cost of two RGBA pixels at byte offsets
// i and j. Two fully transparent samples match at no cost and a
// transparent/visible pair is maximally different; visible samples are compared
// on all four channels.
func rgbaCost(a, b []uint8, i, j int) int64 {
	aa, ba := a[i+3], b[j+3]
	switch {
	case aa == 0 && ba == 0:
		return 0
	case aa == 0 || ba == 0:
		return 4 * 255
	}
	var sum int64
	sum += int64(absDiff(a[i], b[j]))
	sum += int64(absDiff(a[i+1], b[j+1]))
	sum += int64(absDiff(a[i+2], b[j+2]))
	sum += int64(absDiff(aa, ba))
	return sum
}

// absDiff returns |a-b| for two bytes.
func absDiff(a, b uint8) int {
	if a > b {
		return int(a) - int(b)
	}
	return int(b) - int(a)
}
