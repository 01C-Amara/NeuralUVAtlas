#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageStatus {
    Ok,
    Warning,
    Failed,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StageReport {
    pub name: String,
    pub status: StageStatus,
    pub notes: Vec<String>,
}

impl StageReport {
    pub fn new(name: impl Into<String>, status: StageStatus) -> Self {
        Self {
            name: name.into(),
            status,
            notes: Vec::new(),
        }
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.notes.push(note.into());
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PipelineReport {
    pub status: StageStatus,
    pub input_faces: usize,
    pub output_faces: usize,
    pub flipped_uv_triangles: usize,
    pub coverage_ratio: f64,
    pub atlas_occupancy: f64,
    pub stages: Vec<StageReport>,
    pub notes: Vec<String>,
}

impl PipelineReport {
    pub fn ok(input_faces: usize, output_faces: usize) -> Self {
        let coverage_ratio = if input_faces == 0 {
            0.0
        } else {
            output_faces as f64 / input_faces as f64
        };

        Self {
            status: StageStatus::Ok,
            input_faces,
            output_faces,
            flipped_uv_triangles: 0,
            coverage_ratio,
            atlas_occupancy: 0.0,
            stages: Vec::new(),
            notes: Vec::new(),
        }
    }

    pub fn with_stage(mut self, stage: StageReport) -> Self {
        if matches!(stage.status, StageStatus::Failed) {
            self.status = StageStatus::Failed;
        } else if matches!(stage.status, StageStatus::Warning)
            && matches!(self.status, StageStatus::Ok)
        {
            self.status = StageStatus::Warning;
        }
        self.stages.push(stage);
        self
    }
}
