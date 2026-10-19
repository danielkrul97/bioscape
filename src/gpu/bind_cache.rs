/// Bind groups keyed by the exact buffers they bind, rebuilt only when a
/// binding points at a different allocation (capacity growth, ping-pong
/// grids). Creating a bind group per dispatch cost 13-24 creations per tick
/// while the buffers behind them change a few times per run. Holds a few
/// entries so pipelines that alternate between two grid buffers hit every tick.
#[derive(Default)]
pub struct BindGroupCache {
    entries: Vec<(Vec<wgpu::Buffer>, wgpu::BindGroup)>,
}

const MAX_ENTRIES: usize = 4;

impl BindGroupCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// `buffers[i]` is bound at binding `i`, each as its entire range.
    pub fn get(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        label: &str,
        buffers: &[&wgpu::Buffer],
    ) -> &wgpu::BindGroup {
        let hit = self.entries.iter().position(|(bound, _)| {
            bound.len() == buffers.len() && bound.iter().zip(buffers.iter()).all(|(a, b)| a == *b)
        });
        let idx = match hit {
            Some(i) => i,
            None => {
                let entries: Vec<wgpu::BindGroupEntry> = buffers
                    .iter()
                    .enumerate()
                    .map(|(i, b)| wgpu::BindGroupEntry {
                        binding: i as u32,
                        resource: b.as_entire_binding(),
                    })
                    .collect();
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries: &entries,
                });
                if self.entries.len() >= MAX_ENTRIES {
                    self.entries.remove(0);
                }
                self.entries
                    .push((buffers.iter().map(|b| (*b).clone()).collect(), group));
                self.entries.len() - 1
            }
        };
        &self.entries[idx].1
    }
}
