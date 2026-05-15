#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChartKind {
    NeuralCandidate,
    ClassicalCandidate,
    PcaFallback,
    PerFaceFallback,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Chart {
    pub id: usize,
    pub kind: ChartKind,
    pub face_indices: Vec<usize>,
    pub material_id: Option<u32>,
}

impl Chart {
    pub fn new(id: usize, kind: ChartKind, face_indices: Vec<usize>) -> Self {
        Self {
            id,
            kind,
            face_indices,
            material_id: None,
        }
    }

    pub fn face_count(&self) -> usize {
        self.face_indices.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChartQuality {
    pub flipped_triangles: usize,
    pub min_det: f64,
    pub symmetric_dirichlet: f64,
    pub conformal_distortion: f64,
}

impl ChartQuality {
    pub fn valid_zero_flip(self, min_det_threshold: f64) -> bool {
        self.flipped_triangles == 0 && self.min_det >= min_det_threshold
    }
}
