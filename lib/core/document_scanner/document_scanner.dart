/// Public entry point for document scanning.
///
/// The core implementation is Flutter-independent. Processing primitives are
/// exported here for backwards compatibility with existing tests and tools.
library;

export 'document_scanner_core.dart';
export 'document_scanner_pipeline.dart';
export 'processing/contour_detector.dart';
export 'processing/edge_detection.dart';
export 'processing/quadrilateral_detector.dart';
export 'processing/thresholding.dart';
