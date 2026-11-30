// Copyright (c) 2026, the go-images authors
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

package ops

import (
	"errors"
	"image"
	"math"
	"math/rand"
	"reflect"
	"testing"
)

// ellipsePoints samples n points of the ellipse (cx, cy, a, b, theta) for the
// parameter t in [t0, t1], rounded to integer pixels as an edge map would
// deliver them.
func ellipsePoints(cx, cy, a, b, theta, t0, t1 float64, n int) []image.Point {
	ct, st := math.Cos(theta), math.Sin(theta)
	pts := make([]image.Point, 0, n)
	for i := 0; i < n; i++ {
		t := t0 + (t1-t0)*float64(i)/float64(n-1)
		x, y := a*math.Cos(t), b*math.Sin(t)
		pts = append(pts, image.Pt(
			int(math.Round(cx+x*ct-y*st)),
			int(math.Round(cy+x*st+y*ct)),
		))
	}
	return pts
}

// angDiff is the absolute distance between two axis directions, modulo π.
func angDiff(a, b float64) float64 {
	d := math.Mod(a-b, math.Pi)
	if d > math.Pi/2 {
		d -= math.Pi
	}
	if d < -math.Pi/2 {
		d += math.Pi
	}
	return math.Abs(d)
}

func checkEllipse(t *testing.T, e Ellipse, cx, cy, a, b, theta, tolC, tolA, tolAng float64) {
	t.Helper()
	if math.Abs(e.CenterX-cx) > tolC || math.Abs(e.CenterY-cy) > tolC {
		t.Errorf("centre (%.3f, %.3f), want (%.3f, %.3f) ± %g", e.CenterX, e.CenterY, cx, cy, tolC)
	}
	if math.Abs(e.SemiMajor-a) > tolA || math.Abs(e.SemiMinor-b) > tolA {
		t.Errorf("semi-axes (%.3f, %.3f), want (%.3f, %.3f) ± %g", e.SemiMajor, e.SemiMinor, a, b, tolA)
	}
	if e.SemiMinor > e.SemiMajor {
		t.Errorf("semi-axes not sorted: major %.3f < minor %.3f", e.SemiMajor, e.SemiMinor)
	}
	if !e.AngleValid {
		t.Error("AngleValid false on a clearly non-circular ellipse")
	}
	if d := angDiff(e.Angle, theta); d > tolAng {
		t.Errorf("angle %.4f, want %.4f ± %g (mod π)", e.Angle, theta, tolAng)
	}
}

func TestFitEllipseSynthetic(t *testing.T) {
	pts := ellipsePoints(137, 91, 80, 40, 0.6, 0, 2*math.Pi, 240)
	fit, err := FitEllipse(pts, EllipseOptions{})
	if err != nil {
		t.Fatal(err)
	}
	checkEllipse(t, fit.Ellipse, 137, 91, 80, 40, 0.6, 1.5, 1.5, 0.02)
	if fit.Support != len(pts) {
		t.Errorf("Support %d, want all %d points (rounding noise is ½ px, threshold 2 px)", fit.Support, len(pts))
	}
	if fit.RMS > 1 {
		t.Errorf("RMS %.3f px on points with ½ px rounding noise", fit.RMS)
	}
	if len(fit.Inliers) != len(pts) || len(fit.Residuals) != len(pts) {
		t.Errorf("evidence slices %d/%d long, want %d", len(fit.Inliers), len(fit.Residuals), len(pts))
	}
	for i, r := range fit.Residuals {
		if math.IsNaN(r) || math.IsInf(r, 0) {
			t.Errorf("residual %d is %v", i, r)
		}
		if fit.Inliers[i] != (r <= DefaultEllipseInlierThreshold) {
			t.Errorf("Inliers[%d]=%v disagrees with residual %g", i, fit.Inliers[i], r)
		}
	}
}

func TestFitEllipseGap(t *testing.T) {
	// A local gap: only a 210° arc of the rim is visible.
	pts := ellipsePoints(137, 91, 80, 40, 0.6, 0.2, 0.2+3.7, 160)
	fit, err := FitEllipse(pts, EllipseOptions{})
	if err != nil {
		t.Fatal(err)
	}
	checkEllipse(t, fit.Ellipse, 137, 91, 80, 40, 0.6, 3, 3, 0.05)
}

func TestFitEllipseOutliers(t *testing.T) {
	pts := ellipsePoints(137, 91, 80, 40, 0.6, 0, 2*math.Pi, 200)
	rng := rand.New(rand.NewSource(42))
	for i := 0; i < 25; i++ { // 11% outliers, anywhere in the frame
		pts = append(pts, image.Pt(rng.Intn(300), rng.Intn(220)))
	}
	fit, err := FitEllipse(pts, EllipseOptions{})
	if err != nil {
		t.Fatal(err)
	}
	checkEllipse(t, fit.Ellipse, 137, 91, 80, 40, 0.6, 2, 2, 0.03)
	inEllipse := 0
	for i := 0; i < 200; i++ {
		if fit.Inliers[i] {
			inEllipse++
		}
	}
	if inEllipse < 190 {
		t.Errorf("only %d of 200 rim points are inliers", inEllipse)
	}
	if fit.Support > 215 {
		t.Errorf("Support %d: more than 15 of 25 outliers voted", fit.Support)
	}
}

func TestFitEllipseDeterministic(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	pts := ellipsePoints(40, 160, 120, 55, -0.9, 0, 2*math.Pi, 150)
	for i := 0; i < 30; i++ {
		pts = append(pts, image.Pt(rng.Intn(400), rng.Intn(300)))
	}
	a, err := FitEllipse(pts, EllipseOptions{})
	if err != nil {
		t.Fatal(err)
	}
	b, err := FitEllipse(pts, EllipseOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(a, b) {
		t.Errorf("same input, two answers:\n%+v\n%+v", a, b)
	}
}

func TestFitEllipseAngles(t *testing.T) {
	// The angle is the major-axis direction in (-π/2, π/2], wrap included.
	for _, theta := range []float64{0, 0.02, -1.2, 1.55, -1.55, math.Pi / 2} {
		pts := ellipsePoints(200, 200, 90, 30, theta, 0, 2*math.Pi, 200)
		fit, err := FitEllipse(pts, EllipseOptions{})
		if err != nil {
			t.Fatalf("theta %.2f: %v", theta, err)
		}
		want := theta
		for want > math.Pi/2 {
			want -= math.Pi
		}
		for want <= -math.Pi/2 {
			want += math.Pi
		}
		if d := angDiff(fit.Ellipse.Angle, want); d > 0.02 {
			t.Errorf("theta %.2f: angle %.4f, want %.4f", theta, fit.Ellipse.Angle, want)
		}
	}
}

func TestFitEllipseCircle(t *testing.T) {
	// A circle has no major axis: the angle must be reported as undetermined,
	// not as noise.
	pts := ellipsePoints(60, 70, 50, 50, 0.3, 0, 2*math.Pi, 180)
	fit, err := FitEllipse(pts, EllipseOptions{})
	if err != nil {
		t.Fatal(err)
	}
	e := fit.Ellipse
	if e.AngleValid {
		t.Error("AngleValid true on a circle")
	}
	if e.Angle != 0 {
		t.Errorf("Angle %.4f on a circle, want exactly 0", e.Angle)
	}
	if math.Abs(e.CenterX-60) > 1 || math.Abs(e.CenterY-70) > 1 {
		t.Errorf("centre (%.3f, %.3f), want (60, 70)", e.CenterX, e.CenterY)
	}
	if math.Abs(e.SemiMajor-50) > 1 || math.Abs(e.SemiMinor-50) > 1 {
		t.Errorf("semi-axes (%.3f, %.3f), want (50, 50)", e.SemiMajor, e.SemiMinor)
	}
}

func TestFitEllipseDegenerate(t *testing.T) {
	full := ellipsePoints(100, 100, 60, 25, 0.4, 0, 2*math.Pi, 120)

	t.Run("TooFewPoints", func(t *testing.T) {
		for _, n := range []int{0, 1, 5} {
			if _, err := FitEllipse(full[:n], EllipseOptions{}); !errors.Is(err, ErrEllipsePoints) {
				t.Errorf("%d points: err %v, want ErrEllipsePoints", n, err)
			}
		}
	})
	t.Run("Collinear", func(t *testing.T) {
		var pts []image.Point
		for x := 0; x < 50; x++ {
			pts = append(pts, image.Pt(x, 2*x+7))
		}
		if _, err := FitEllipse(pts, EllipseOptions{}); !errors.Is(err, ErrEllipseCollinear) {
			t.Errorf("err %v, want ErrEllipseCollinear", err)
		}
	})
	t.Run("AllIdentical", func(t *testing.T) {
		pts := make([]image.Point, 20)
		if _, err := FitEllipse(pts, EllipseOptions{}); !errors.Is(err, ErrEllipseCollinear) {
			t.Errorf("err %v, want ErrEllipseCollinear", err)
		}
	})
	t.Run("BadOptions", func(t *testing.T) {
		for _, opt := range []EllipseOptions{
			{InlierThreshold: -1},
			{InlierThreshold: math.NaN()},
			{InlierThreshold: math.Inf(1)},
			{Iterations: -2},
		} {
			if _, err := FitEllipse(full, opt); !errors.Is(err, ErrEllipseOptions) {
				t.Errorf("opt %+v: err %v, want ErrEllipseOptions", opt, err)
			}
		}
	})
	t.Run("NoFit", func(t *testing.T) {
		// An impossible threshold: no six integer pixels lie within 1e-9 px
		// of any ellipse.
		_, err := FitEllipse(full, EllipseOptions{InlierThreshold: 1e-9})
		if !errors.Is(err, ErrEllipseNoFit) {
			t.Errorf("err %v, want ErrEllipseNoFit", err)
		}
	})
}

func TestFitEllipseNeverNaN(t *testing.T) {
	// Random garbage, degenerate shapes and huge coordinates: either a clean
	// error or a finite fit, never a NaN.
	rng := rand.New(rand.NewSource(1))
	for trial := 0; trial < 300; trial++ {
		n := rng.Intn(40)
		pts := make([]image.Point, n)
		for i := range pts {
			switch trial % 4 {
			case 0:
				pts[i] = image.Pt(rng.Intn(100), rng.Intn(100))
			case 1: // nearly collinear
				x := rng.Intn(1000)
				pts[i] = image.Pt(x, x+rng.Intn(3))
			case 2: // few distinct positions
				pts[i] = image.Pt(rng.Intn(4), rng.Intn(4))
			case 3: // large coordinates
				pts[i] = image.Pt(rng.Intn(1<<29), rng.Intn(1<<29))
			}
		}
		fit, err := FitEllipse(pts, EllipseOptions{Iterations: 32})
		if err != nil {
			continue
		}
		e := fit.Ellipse
		for name, v := range map[string]float64{"cx": e.CenterX, "cy": e.CenterY, "major": e.SemiMajor, "minor": e.SemiMinor, "angle": e.Angle, "rms": fit.RMS} {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				t.Errorf("trial %d: %s is %v (points %v)", trial, name, v, pts)
			}
		}
		if e.SemiMinor > e.SemiMajor {
			t.Errorf("trial %d: axes not sorted", trial)
		}
		if !e.AngleValid && e.Angle != 0 {
			t.Errorf("trial %d: invalid angle not zeroed", trial)
		}
	}
}
