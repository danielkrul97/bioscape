/// Bind group bound to a fixed list of buffers, rebuilt only when one of the
/// buffers is a different allocation (capacity growth, ping-pong grids).
/// Creating a bind group per dispatch cost ~13-24 creations per tick; the
/// buffers behind them change a few times per run.
#[derive(Default)]
pub struct BindGroupCache {
    bound: Vec<wgpu::Buffer>,
    group: Option<wgpu::BindGroup>,
}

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
        let stale = self.group.is_none()
            || self.bound.len() != buffers.len()
            || self.bound.iter().zip(buffers.iter()).any(|(a, b)| a != *b);
        if stale {
            let entries: Vec<wgpu::BindGroupEntry> = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            self.group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries,
            }));
            self.bound.clear();
            self.bound.extend(buffers.iter().map(|b| (*b).clone()));
        }
        self.group.as_ref().unwrap()
    }
}
