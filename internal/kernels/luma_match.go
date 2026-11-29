package kernels

// LumaHistogram returns the 256-bin Rec. 601 luminance histogram (luminance
// rounded to the nearest integer with ClampByte, the same convention Grayscale
// and Histogram use) of the visible pixels of src, together with the number of
// pixels that contributed. A pixel is visible exactly when its alpha byte is
// non-zero: fully transparent pixels are skipped, so they neither fill a bin
// nor inflate the sample count, and cannot bias the distribution that drives a
// histogram match. Semi-transparent pixels are visible and take part. src is an
// RGBA slice.
func LumaHistogram(src []uint8) (hist [256]int, visible int) {
	for i := 0; i < len(src); i += 4 {
		if src[i+3] == 0 {
			continue
		}
		y := ClampByte(0.299*float64(src[i]) + 0.587*float64(src[i+1]) + 0.114*float64(src[i+2]))
		hist[y]++
		visible++
	}
	return hist, visible
}

// LumaCDFMapping builds the monotone, non-decreasing 8-bit luminance lookup
// table that maps the source distribution onto the reference distribution by
// matching their cumulative distribution functions (Gonzalez & Woods,
// Digital Image Processing): for each source level s, M[s] is the smallest
// reference level r whose normalised CDF is at least the source's normalised
// CDF at s. srcHist and refHist are 256-bin luminance histograms; srcN and
// refN are the numbers of visible pixels that produced them, and both must be
// positive (the caller falls back to the identity mapping otherwise).
//
// The CDF comparison is carried out on the raw cumulative counts with integer
// cross multiplication (cdfS*refN >= cdfR*srcN), so the result is free of
// floating-point rounding and reproducible bit-for-bit; when the two
// cumulative probabilities tie exactly the smallest reference level wins,
// which is what the "smallest r with CDF_ref(r) >= CDF_src(s)" definition
// prescribes and what keeps M non-decreasing. Levels with a zero source count
// keep the table flat, so the mapping is still defined for every byte value
// even when the source uses only a few grey levels.
func LumaCDFMapping(srcHist, refHist [256]int, srcN, refN int) [256]uint8 {
	var m [256]uint8
	j := 0
	// refCum is the reference CDF at level j, initialised with the mass of bin
	// 0 so the first source level can legitimately map to reference level 0.
	refCum := refHist[0]
	srcCum := 0
	for s := 0; s < 256; s++ {
		srcCum += srcHist[s]
		if srcHist[s] == 0 {
			// No source pixel ends here; hold the previous target.
			if s > 0 {
				m[s] = m[s-1]
			}
			continue
		}
		// Advance j to the first reference level whose CDF reaches srcCum/srcN.
		for j < 255 && refCum*srcN < srcCum*refN {
			j++
			refCum += refHist[j]
		}
		m[s] = uint8(j)
	}
	return m
}

// identityLuma is the no-op luminance table returned when a histogram match is
// undefined (no visible pixels in the source or the reference): every level
// maps to itself, so the colour channels are returned unchanged.
func identityLuma() [256]uint8 {
	var m [256]uint8
	for i := range m {
		m[i] = uint8(i)
	}
	return m
}

// MatchLuminance applies the precomputed luminance mapping m to src and writes
// the result into dst, preserving hue, saturation and alpha. Each visible
// pixel's Rec. 601 luminance y is replaced by m[y]; the three colour channels
// are scaled about black by the ratio m[y]/y (rounded and clamped), so their
// proportions — and therefore the pixel's hue — are retained as closely as
// byte arithmetic allows. A black pixel (y == 0) has no proportions to keep and
// becomes the neutral grey (m[0], m[0], m[0]); fully transparent pixels
// (alpha 0) are copied verbatim, so their colour bytes never enter a visible
// pixel. dst and src must be RGBA slices of equal length.
func MatchLuminance(dst, src []uint8, m [256]uint8) {
	copy(dst, src)
	for i := 0; i < len(src); i += 4 {
		if src[i+3] == 0 {
			continue
		}
		y := ClampByte(0.299*float64(src[i]) + 0.587*float64(src[i+1]) + 0.114*float64(src[i+2]))
		target := m[y]
		if y == 0 {
			dst[i] = target
			dst[i+1] = target
			dst[i+2] = target
			continue
		}
		scale := float64(target) / float64(y)
		dst[i] = ClampByte(float64(src[i]) * scale)
		dst[i+1] = ClampByte(float64(src[i+1]) * scale)
		dst[i+2] = ClampByte(float64(src[i+2]) * scale)
	}
}

// MatchLuminanceHistogram is the all-in-one kernel the public operation calls:
// it builds the visible-pixel luminance histograms of src and ref, derives the
// CDF-matching lookup (or the identity table when either image has no visible
// pixels) and applies it to src into dst. Fully transparent pixels of src are
// copied through untouched and take no part in either histogram. dst and src
// must be RGBA slices of equal length; ref may have any length.
func MatchLuminanceHistogram(dst, src, ref []uint8) {
	srcHist, srcN := LumaHistogram(src)
	refHist, refN := LumaHistogram(ref)
	var m [256]uint8
	if srcN == 0 || refN == 0 {
		m = identityLuma()
	} else {
		m = LumaCDFMapping(srcHist, refHist, srcN, refN)
	}
	MatchLuminance(dst, src, m)
}
