/// CPU copy of the bits last written to a per-slot GPU array, so a caller that
/// rebuilds the whole array every tick only re-sends the rows that changed.
/// Rows are compared bitwise; runs of dirty rows separated by short clean
/// gaps are merged, and many scattered runs collapse into one span upload,
/// so the number of `write_buffer` calls stays bounded. The GPU buffer ends
/// up with exactly the bytes a full upload would have written.
#[derive(Default)]
pub struct RowMirror {
    words: Vec<u32>,
    /// Leading words known to match the GPU buffer; rows past it are dirty.
    synced: usize,
    runs: Vec<(usize, usize)>,
}

const MERGE_GAP_BYTES: usize = 256;
const MAX_RUNS: usize = 16;

impl RowMirror {
    pub fn new() -> Self {
        Self::default()
    }

    /// Make `buf[0..data.len()]` equal `data`, where `data` is a sequence of
    /// rows of `row_len` elements.
    pub fn upload<T: bytemuck::Pod>(
        &mut self,
        queue: &wgpu::Queue,
        buf: &wgpu::Buffer,
        data: &[T],
        row_len: usize,
    ) {
        let new: &[u32] = bytemuck::cast_slice(data);
        let wpr = row_len * std::mem::size_of::<T>() / 4;
        assert!(wpr > 0 && new.len() % wpr == 0, "row layout mismatch");
        if self.words.len() < new.len() {
            self.words.resize(new.len(), 0);
        }
        let rows = new.len() / wpr;
        let gap_rows = (MERGE_GAP_BYTES / (wpr * 4)).max(1);
        let dirty = |r: usize, words: &[u32], synced: usize| {
            let (a, b) = (r * wpr, (r + 1) * wpr);
            b > synced || words[a..b] != new[a..b]
        };
        self.runs.clear();
        let mut r = 0;
        while r < rows {
            if !dirty(r, &self.words, self.synced) {
                r += 1;
                continue;
            }
            let start = r;
            let mut end = r + 1;
            let mut probe = end;
            while probe < rows && probe - end < gap_rows {
                if dirty(probe, &self.words, self.synced) {
                    end = probe + 1;
                }
                probe += 1;
            }
            self.runs.push((start, end));
            r = probe;
        }
        if self.runs.len() > MAX_RUNS {
            let span = (self.runs[0].0, self.runs[self.runs.len() - 1].1);
            self.runs.clear();
            self.runs.push(span);
        }
        for &(start, end) in &self.runs {
            let (a, b) = (start * wpr, end * wpr);
            queue.write_buffer(buf, (a * 4) as u64, bytemuck::cast_slice(&new[a..b]));
            self.words[a..b].copy_from_slice(&new[a..b]);
        }
        self.synced = self.synced.max(new.len());
    }
}
