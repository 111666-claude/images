package images

import (
	"container/heap"
	"fmt"
	"image"
	"image/color"

	"github.com/go-images/images/internal/kernels"
)

// Watershed performs marker-based watershed segmentation of a grayscale height
// map, the segmentation analogue of flooding a terrain from labelled springs:
// each seed grows outward through the four-connected neighbourhood, always
// reaching the lowest unclaimed pixel first, so expansion stops at bright
// ridges instead of crossing them the way plain dilation would.
//
// height is the terrain: any image.Image, reduced to its Rec. 601 luminance
// (the same conversion Grayscale uses), with low values acting as basins and
// high values as ridges. seeds holds the non-negative marker labels as gray
// values — 0 means unseeded, 1..255 are region labels — and must have exactly
// the same Bounds as height. mask is optional (pass nil for none); when given
// it must also share height's Bounds, and pixels whose mask value is 0 are
// excluded from the flood: they are never labelled and never crossed. Every
// seed pixel must lie inside the mask.
//
// The flood is a priority-first expansion (Vincent–Soille style): a heap
// ordered by height, then by insertion order, drains the lowest frontier pixel
// and claims its unlabelled four-connected neighbours for that pixel's label.
// The insertion-order tie-break makes the split of a flat plateau between
// competing markers fully deterministic — the same inputs always produce the
// same labels.
//
// It returns two freshly allocated, origin-anchored *image.Gray of the same
// dimensions as height; neither height, seeds nor mask is modified. labels
// holds the region label of every pixel (0 for pixels outside the mask or in a
// masked-off component that no seed could reach). boundary marks the watershed
// lines: 255 on every labelled pixel that has a four-connected neighbour with
// a different label, 0 elsewhere. With no seed pixels at all both results are
// all zero and no error is returned. It returns an error if seeds is nil, if
// the bounds of seeds or mask differ from height's, or if a seed lies outside
// the mask.
func Watershed(height, seeds image.Image, mask image.Image) (labels, boundary *image.Gray, err error) {
	if seeds == nil {
		return nil, nil, fmt.Errorf("images: watershed: seeds must not be nil")
	}
	b := height.Bounds()
	if seeds.Bounds() != b {
		return nil, nil, fmt.Errorf("images: watershed: seeds bounds %v differ from height bounds %v", seeds.Bounds(), b)
	}
	if mask != nil && mask.Bounds() != b {
		return nil, nil, fmt.Errorf("images: watershed: mask bounds %v differ from height bounds %v", mask.Bounds(), b)
	}
	w, h := b.Dx(), b.Dy()

	// Reduce the height map to its luminance plane, exactly as Grayscale does.
	src := ToRGBA(height)
	grey := newLike(src)
	kernels.Grayscale(grey.Pix, src.Pix)

	labels = image.NewGray(image.Rect(0, 0, w, h))
	var pq wsHeap

	grayAt := func(img image.Image, x, y int) uint8 {
		return color.GrayModel.Convert(img.At(b.Min.X+x, b.Min.Y+y)).(color.Gray).Y
	}
	inside := func(x, y int) bool {
		return mask == nil || grayAt(mask, x, y) != 0
	}

	// Plant the seeds in row-major scan order; the scan order fixes the
	// insertion sequence that breaks height ties deterministically.
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			sv := grayAt(seeds, x, y)
			if sv == 0 {
				continue
			}
			if !inside(x, y) {
				return nil, nil, fmt.Errorf("images: watershed: seed at (%d, %d) lies outside the mask", b.Min.X+x, b.Min.Y+y)
			}
			labels.Pix[y*w+x] = sv
			pq = append(pq, wsItem{height: grey.Pix[4*(y*w+x)], seq: len(pq), x: x, y: y})
		}
	}
	heap.Init(&pq)

	// Priority-flood: claim each unlabelled in-mask neighbour for the label of
	// the lowest frontier pixel.
	seq := len(pq)
	for pq.Len() > 0 {
		it := heap.Pop(&pq).(wsItem)
		lab := labels.Pix[it.y*w+it.x]
		for _, nb := range [...]struct{ dx, dy int }{{1, 0}, {-1, 0}, {0, 1}, {0, -1}} {
			nx, ny := it.x+nb.dx, it.y+nb.dy
			if nx < 0 || nx >= w || ny < 0 || ny >= h {
				continue
			}
			ni := ny*w + nx
			if labels.Pix[ni] != 0 || !inside(nx, ny) {
				continue
			}
			labels.Pix[ni] = lab
			heap.Push(&pq, wsItem{height: grey.Pix[4*ni], seq: seq, x: nx, y: ny})
			seq++
		}
	}

	// Watershed lines: every labelled pixel touching a different label.
	boundary = image.NewGray(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			lab := labels.Pix[y*w+x]
			if lab == 0 {
				continue
			}
			for _, nb := range [...]struct{ dx, dy int }{{1, 0}, {-1, 0}, {0, 1}, {0, -1}} {
				nx, ny := x+nb.dx, y+nb.dy
				if nx < 0 || nx >= w || ny < 0 || ny >= h {
					continue
				}
				if nl := labels.Pix[ny*w+nx]; nl != 0 && nl != lab {
					boundary.Pix[y*w+x] = 255
					break
				}
			}
		}
	}
	return labels, boundary, nil
}

// wsItem is one frontier pixel in the watershed priority queue. seq is the
// insertion sequence number; it breaks height ties so that equal-height
// expansion is FIFO and the segmentation is deterministic.
type wsItem struct {
	height uint8
	seq    int
	x, y   int
}

// wsHeap is a min-heap of frontier pixels ordered by (height, seq).
type wsHeap []wsItem

func (p wsHeap) Len() int { return len(p) }

func (p wsHeap) Less(i, j int) bool {
	if p[i].height != p[j].height {
		return p[i].height < p[j].height
	}
	return p[i].seq < p[j].seq
}

func (p wsHeap) Swap(i, j int) { p[i], p[j] = p[j], p[i] }

func (p *wsHeap) Push(x any) { *p = append(*p, x.(wsItem)) }

func (p *wsHeap) Pop() any {
	old := *p
	n := len(old)
	it := old[n-1]
	*p = old[:n-1]
	return it
}
