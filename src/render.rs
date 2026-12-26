//! wgpu drawing inside egui's render pass.
use crate::model::{Mesh, Obj};
use std::collections::HashMap;
use eframe::egui_wgpu::{self, wgpu};
use glam::{Mat4, Vec3};
use std::sync::Arc;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ObjU { pub model: [[f32; 4]; 4], pub color: [f32; 4], pub pad: [f32; 44] }
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Globals { view_proj: [[f32; 4]; 4], light: [f32; 4] }
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vert { pub pos: [f32; 3], pub color: [f32; 3] }

const SHADER: &str = r#"
struct G { view_proj: mat4x4<f32>, light: vec4<f32> };
struct O { model: mat4x4<f32>, color: vec4<f32> };
@group(0) @binding(0) var<uniform> g: G;
@group(1) @binding(0) var<uniform> o: O;
struct V { @builtin(position) clip: vec4<f32>, @location(0) world: vec3<f32> };
@vertex fn vs_mesh(@location(0) p: vec3<f32>) -> V {
  let w = o.model * vec4<f32>(p, 1.0);
  return V(g.view_proj * w, w.xyz);
}
fn lin(c: vec3<f32>) -> vec3<f32> { return pow(c, vec3<f32>(2.2)); }
fn shade(v: V) -> vec3<f32> {
  let n = normalize(cross(dpdx(v.world), dpdy(v.world)));
  let d = abs(dot(n, normalize(g.light.xyz)));
  return o.color.rgb * (0.35 + 0.7 * d);
}
@fragment fn fs_mesh(v: V) -> @location(0) vec4<f32> { return vec4<f32>(shade(v), 1.0); }
@fragment fn fs_mesh_srgb(v: V) -> @location(0) vec4<f32> { return vec4<f32>(lin(shade(v)), 1.0); }
struct L { @builtin(position) clip: vec4<f32>, @location(0) color: vec3<f32> };
@vertex fn vs_flat(@location(0) p: vec3<f32>, @location(1) c: vec3<f32>) -> L { return L(g.view_proj * vec4<f32>(p, 1.0), c); }
@fragment fn fs_flat(v: L) -> @location(0) vec4<f32> { return vec4<f32>(v.color, 1.0); }
@fragment fn fs_flat_srgb(v: L) -> @location(0) vec4<f32> { return vec4<f32>(lin(v.color), 1.0); }
"#;

struct GpuMesh { vb: wgpu::Buffer, ib: wgpu::Buffer, n: u32 }

pub struct Gpu {
    mesh: wgpu::RenderPipeline,
    tri: wgpu::RenderPipeline,
    line: wgpu::RenderPipeline,
    g_buf: wgpu::Buffer,
    g_bind: wgpu::BindGroup,
    o_layout: wgpu::BindGroupLayout,
    o_buf: Option<(wgpu::Buffer, wgpu::BindGroup)>,
    meshes: Vec<Arc<GpuMesh>>,
    cache: HashMap<usize, (Arc<Mesh>, Arc<GpuMesh>)>,
}

impl Gpu {
    pub fn new(rs: &egui_wgpu::RenderState, samples: u32) -> Self {
        let d = &rs.device;
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let layout = |dynamic: bool| d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: dynamic, min_binding_size: None },
                count: None,
            }],
        });
        let (g_layout, o_layout) = (layout(false), layout(true));
        let pl_mesh = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&g_layout), Some(&o_layout)], immediate_size: 0 });
        let pl_flat = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&g_layout)], immediate_size: 0 });
        let srgb = rs.target_format.is_srgb();
        let make = |pl: &wgpu::PipelineLayout, vs: &str, fs: &str, attrs: &[wgpu::VertexAttribute], stride: u64, topo| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: Some(pl),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some(vs), compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout { array_stride: stride, step_mode: wgpu::VertexStepMode::Vertex, attributes: attrs })] },
                primitive: wgpu::PrimitiveState { topology: topo, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState { format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual), stencil: Default::default(), bias: Default::default() }),
                multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
                fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some(fs), compilation_options: Default::default(),
                    targets: &[Some(rs.target_format.into())] }),
                multiview_mask: None,
                cache: None,
            })
        };
        let pos = wgpu::vertex_attr_array![0 => Float32x3];
        let pc = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];
        let mesh = make(&pl_mesh, "vs_mesh", if srgb { "fs_mesh_srgb" } else { "fs_mesh" }, &pos, 12, wgpu::PrimitiveTopology::TriangleList);
        let fs_flat = if srgb { "fs_flat_srgb" } else { "fs_flat" };
        let tri = make(&pl_flat, "vs_flat", fs_flat, &pc, 24, wgpu::PrimitiveTopology::TriangleList);
        let line = make(&pl_flat, "vs_flat", fs_flat, &pc, 24, wgpu::PrimitiveTopology::LineList);
        let g_buf = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let g_bind = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &g_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: g_buf.as_entire_binding() }] });
        Gpu { mesh, tri, line, g_buf, g_bind, o_layout, o_buf: None, meshes: Vec::new(), cache: HashMap::new() }
    }

    /// Upload new display meshes and drop unused ones after the object list changes.
    pub fn sync(&mut self, d: &wgpu::Device, objects: &[Obj]) {
        let mut next = HashMap::new();
        self.meshes = objects.iter().map(|o| {
            let key = Arc::as_ptr(&o.mesh) as usize;
            let gpu = next.entry(key).or_insert_with(|| self.cache.get(&key).filter(|c| Arc::ptr_eq(&c.0, &o.mesh)).cloned().unwrap_or_else(|| (o.mesh.clone(), Arc::new(GpuMesh {
                vb: d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&o.mesh.pos), usage: wgpu::BufferUsages::VERTEX }),
                ib: d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&o.mesh.idx), usage: wgpu::BufferUsages::INDEX }),
                n: o.mesh.idx.len() as u32,
            }))));
            gpu.1.clone()
        }).collect();
        self.cache = next;
        let buf = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: (objects.len().max(1) * 256) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.o_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &buf, offset: 0, size: wgpu::BufferSize::new(256) }) }] });
        self.o_buf = Some((buf, bind));
    }
}

pub struct Frame {
    pub view_proj: Mat4,
    pub light: Vec3,
    pub objects: Vec<ObjU>,
    pub tris: Vec<Vert>,
    pub lines: Vec<Vert>,
}
pub struct Scene { pub frame: Frame, pub buffers: std::sync::Mutex<Option<(wgpu::Buffer, wgpu::Buffer)>> }

impl egui_wgpu::CallbackTrait for Scene {
    fn prepare(&self, d: &wgpu::Device, q: &wgpu::Queue, _: &egui_wgpu::ScreenDescriptor, _: &mut wgpu::CommandEncoder, res: &mut egui_wgpu::CallbackResources) -> Vec<wgpu::CommandBuffer> {
        let gpu: &Gpu = res.get().expect("gpu");
        let f = &self.frame;
        q.write_buffer(&gpu.g_buf, 0, bytemuck::bytes_of(&Globals { view_proj: f.view_proj.to_cols_array_2d(), light: f.light.extend(0.0).to_array() }));
        if let Some((buf, _)) = &gpu.o_buf {
            if !f.objects.is_empty() { q.write_buffer(buf, 0, bytemuck::cast_slice(&f.objects)); }
        }
        let vb = |v: &Vec<Vert>| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(v), usage: wgpu::BufferUsages::VERTEX });
        *self.buffers.lock().unwrap() = Some((vb(&f.tris), vb(&f.lines)));
        Vec::new()
    }
    fn paint(&self, _: eframe::egui::PaintCallbackInfo, pass: &mut wgpu::RenderPass<'static>, res: &egui_wgpu::CallbackResources) {
        let gpu: &Gpu = res.get().expect("gpu");
        pass.set_bind_group(0, &gpu.g_bind, &[]);
        if let Some((tris, lines)) = self.buffers.lock().unwrap().as_ref() {
            for (p, b, n) in [(&gpu.tri, tris, self.frame.tris.len()), (&gpu.line, lines, self.frame.lines.len())] {
                pass.set_pipeline(p);
                pass.set_vertex_buffer(0, b.slice(..));
                pass.draw(0..n as u32, 0..1);
            }
        }
        if let Some((_, bind)) = &gpu.o_buf {
            pass.set_pipeline(&gpu.mesh);
            for (i, m) in gpu.meshes.iter().enumerate().take(self.frame.objects.len()) {
                pass.set_bind_group(1, bind, &[(i * 256) as u32]);
                pass.set_vertex_buffer(0, m.vb.slice(..));
                pass.set_index_buffer(m.ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..m.n, 0, 0..1);
            }
        }
    }
}
