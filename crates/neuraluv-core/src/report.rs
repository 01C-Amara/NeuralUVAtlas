#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageStatus {
    Ok,
    Warning,
    Failed,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PipelineReport {
    pub status: StageStatus,
    pub input_faces: usize,
    pub output_faces: usize,
    pub flipped_uv_triangles: usize,
    pub notes: Vec<String>,
}

impl PipelineReport {
    pub fn ok(input_faces: usize, output_faces: usize) -> Self {
        Self {
            status: StageStatus::Ok,
            input_faces,
            output_faces,
            flipped_uv_triangles: 0,
            notes: Vec::new(),
        }
    }
}
