#import "template.typ": nursery-template

#show: nursery-template.with(
  title: "Nursery - Feature Implementation",
  front-page-title: "Feature Implementation",
  author: "Toni Fey",
  accent-color: rgb("#4A9B9B"),
  icon: "images/logo_with_subtitle_transparent.svg",
)

= Introduction

In this guide, I explain how I implemented the individual features of Nursery. I describe not only what each feature does for users, but also how it is technically structured: which widgets and data models are involved, how data flows through the application, and how states, user interactions, and interfaces work together.

Whenever it helps with understanding, I also explain the theoretical foundations behind an implementation. This includes, for example, the interaction between widgets and states in Flutter, asynchronous processes, authentication, and communication with Supabase. The theory is intended to make the specific decisions made in the project understandable and should not be viewed in isolation from the implementation.

This manual follows the application's functions. It is intended to help readers understand the technical concepts and the key implementation steps. Where necessary, I distinguish between productive application logic, placeholders, and functions that currently use demo data.

= Technical Architecture

== Source-Code Organization

The source code is organized by responsibility rather than by individual feature. The main directories are:

- `lib/main.dart` initializes the application and builds its root widget tree.
- `lib/core/` contains cross-cutting state and services, including responsive layout state, locale selection, authentication routing, and the current user profile.
- `lib/screens/` contains screen-level compositions such as the dashboard and account menu.
- `lib/widgets/` contains reusable interface components and dashboard sections.
- `lib/models/` defines the typed data objects displayed by the interface.
- `lib/data/` contains data-generation logic currently used to populate parts of the interface with demo data.
- `lib/l10n/` contains the generated localization API and translated application strings.

This organization gives each feature a path from its visible widget to the data it displays, while shared concerns such as authentication and localization remain outside individual feature widgets.

== Application Startup and Composition

Application startup begins in `main()`. It initializes the Supabase client asynchronously and only then calls `runApp`. The root `Nursery` widget builds a `MaterialApp`, applies the theme, and connects the generated localization delegates and supported locales.

The main widget composition is:

```text
main()
  -> Supabase.initialize()
  -> Nursery / MaterialApp
  -> NurseryHomePage (responsive application shell)
  -> AuthGate
       -> LoginScreen when there is no active session
       -> Dashboard when an authenticated session exists
```

`NurseryHomePage` is responsible for the application shell rather than the dashboard's feature content. It uses `LayoutBuilder` to select desktop, small-screen, or other layouts. On desktop it can display `MainDrawer`; on smaller screens it uses a bottom navigation bar. The current width categories are also published through the layout notifiers in `lib/core/app_layout_state.dart` so dashboard widgets can adapt their spacing and presentation.

== Authentication and Shared State

`AuthGate` observes Supabase authentication state and uses a `StreamBuilder` to choose between `LoginScreen` and `Dashboard`. When the session changes, it also synchronizes the profile. It first checks the authentication user's display-name metadata and, when that is missing, requests the first and last name from the `userData` table. A request counter and user-ID checks prevent a delayed profile response from overwriting data for a newer session.

The project uses several distinct state mechanisms:

- `StatefulWidget` state manages values local to a screen or component, such as a selected tab or expanded navigation drawer.
- `ValueNotifier` instances in `app_layout_state.dart` and `app_locale.dart` expose a small amount of application-wide reactive state.
- `Globals` is a singleton that holds the current user's profile and name for access by separate widgets.
- Supabase's authentication stream represents the signed-in session; it is not the same thing as local widget state.

These mechanisms have different lifetimes and responsibilities. The feature chapters identify which one a feature uses and explain the consequences for rebuilding, asynchronous work, and cleanup.

== Screens, Data, and Localization

`Dashboard` composes the top bar, information bar, shift handover section, quick actions, and priority-patient table inside a scrollable layout. The individual sections live under `lib/widgets/dashboard/`. Data objects such as `PriorityPatientRow` and `ShiftHandoverNote` are defined separately from the widgets that render them.

The patient and employee generators in `lib/data/` create local demo data; they do not represent a live query to Supabase. Navigation entries for areas that are not implemented yet display a placeholder dialog. This distinction matters when following a value from a screen back to its source.

Localization is generated from the ARB resources and exposed through `AppLocalizations`. `app_locale.dart` provides a `ValueNotifier` for selecting an application locale; when it changes, the root `MaterialApp` rebuilds with that locale. If the device locale is unsupported, the application falls back to English.

== Reading the Feature Chapters

Each feature chapter can now follow the implementation from the user interaction to the responsible widget, state, model, and data source. Code excerpts should be read alongside the named source files: the excerpts explain the important decisions, while the repository remains the complete and current implementation. Relevant theory, tests, and current limitations are discussed with the feature they explain, rather than as unrelated background material.

= Priority Patient Table

== Goal and User-Visible Behavior

The priority-patient table gives dashboard users a compact overview of patients who may need attention. It displays each patient's name and room, status, oxygen saturation, pulse, temperature, and the time since the last synchronization. Users can sort the table by its columns and move through the results page by page. On narrow screens, the columns remain available through horizontal scrolling.

The table supports two data sources. A parent can supply a list of `PriorityPatientRow` objects, which is useful when the data comes from another feature or a test. If no list is supplied, the widget generates 32 demo patients. The current demo implementation is local and does not retrieve patient measurements from Supabase.

== Component and Data Flow

The path from the dashboard to an on-screen cell is:

```text
Dashboard
  -> DashboardPriorityPatientsTable
       -> supplied patients OR DemoPatientDataGenerator
       -> List<PriorityPatientRow>
       -> TableView<PriorityPatientRow>
            -> TableViewColumn.cellBuilder
                 -> Text or Pill
```

`Dashboard` composes `DashboardPriorityPatientsTable` as one of its sections. The feature-specific widget decides which data source to use and defines the columns. `TableView<T>` handles generic table behavior, such as sorting, pagination, horizontal scrolling, and row taps. This separation means the same table can render other row types by supplying different `TableViewColumn<T>` definitions.

== Data Model

`PriorityPatientRow` is the typed boundary between data generation and presentation. It contains display values and sort values; for example, `status` is used as a label while `statusPriority` provides a numeric order for sorting.

```dart
class PriorityPatientRow {
  const PriorityPatientRow({
    required this.name,
    required this.room,
    required this.status,
    required this.statusPriority,
    required this.statusColor,
    required this.spo2,
    required this.pulse,
    required this.temp,
    required this.lastSyncMinutes,
    required this.lastSyncLabel,
  });

  final String name;
  final String room;
  final String status;
  final int statusPriority;
  final Color statusColor;
  final int spo2;
  final int pulse;
  final double temp;
  final int lastSyncMinutes;
  final String lastSyncLabel;
}
```

Keeping this information in a model instead of passing loosely related values to each cell makes the table's input explicit and lets Dart check the types used by the generator, comparators, and builders.

== Generating Demo Patients

`DemoPatientDataGenerator.generatePriorityPatients` first validates the requested count and then generates exactly that many rows. Its optional random seed makes test data repeatable. Each generated row receives a room based on its index, so rooms are distinct within one generated list.

The status distribution is selected from a random integer between zero and nine:

```dart
final status = switch (_random.nextInt(10)) {
  < 1 => _PatientStatus.hospitalized,
  < 2 => _PatientStatus.critical,
  < 5 => _PatientStatus.warning,
  _ => _PatientStatus.stable,
};
```

This assigns 10% of generated patients to `Hospitalized`, 10% to `Critical`, 30% to `Warning`, and 50% to `Stable`. A status profile then supplies the label, priority, color, and allowed measurement ranges. For example, critical rows use red and generate oxygen saturation from 85 to 92, pulse from 110 to 145, and temperature from 38.0°C to 40.5°C. Stable rows use green and different ranges. The helper `_between(minimum, maximum)` includes both endpoints; temperature is stored in tenths during generation and divided by ten before it is added to the model.

These are synthetic values for displaying and testing the interface. They are not measurements, clinical rules, or recommendations for patient care.

== Widget Lifecycle and Data Selection

The dashboard widget keeps generated demo rows in its `State`. It only creates them when no external list has been provided:

```dart
@override
void initState() {
  super.initState();
  if (widget.patients == null) {
    _generateDemoPatients();
  }
}
```

`didUpdateWidget` regenerates the demo list if the externally supplied list is removed or if `demoPatientCount` changes. `_generateDemoPatients` creates the requested number of rows and sorts them by descending `statusPriority`, putting higher-priority statuses first. In `build`, `widget.patients ?? _demoPatients` selects the external data when present and otherwise uses the generated list.

This is an example of separating persistent widget state from values calculated during `build`: generated rows are retained between rebuilds rather than randomized each time the dashboard redraws.

== Column Rendering, Sorting, and Localization

Each `TableViewColumn<PriorityPatientRow>` defines a localized heading, a cell builder, and a comparator. The status column, for example, renders a colored `Pill` and sorts using the numeric priority:

```dart
TableViewColumn(
  label: localizations.status,
  cellBuilder: (context, patient) => Pill(
    text: _localizedStatus(localizations, patient.status),
    color: patient.statusColor,
  ),
  compare: (first, second) =>
      first.statusPriority.compareTo(second.statusPriority),
)
```

The `TableView<T>` stores the active column and sort direction in its state. When building the displayed rows, it copies the input list before sorting:

```dart
final rows = List<T>.of(widget.rows);
final compare = widget.columns[sortColumnIndex].compare;
rows.sort((first, second) {
  final result = compare(first, second);
  return _ascending ? result : -result;
});
```

Copying avoids mutating a list owned by the parent widget. Tapping the same heading again reverses the sort direction; selecting another heading starts in ascending order. The specific patient table supplies comparators for name, status priority, measurements, and synchronization time.

Status values in the model are language-neutral English identifiers. `_localizedStatus` maps known values such as `Critical`, `Warning`, `Stable`, and `Hospitalized` to `AppLocalizations` strings. The fallback branch returns an unrecognized status unchanged, so an unknown value remains visible instead of disappearing.

`itemsPerPage: 7` configures the dashboard instance. `TableView` calculates the visible slice from `currentPage` and `itemsPerPage`; the page controls update `currentPage` inside `setState`, which rebuilds the widget with the selected slice. Desktop layouts expose numbered page buttons, while other layouts show a compact current-page/total-pages label. The table also uses a horizontal `SingleChildScrollView` so columns wider than the available screen can still be reached.

== Tests and Verification

The implementation is covered at two levels:

- `test/demo_patient_data_generator_test.dart` checks the requested row count, unique rooms, each status's color and measurement ranges, and repeatability when a seed is supplied.
- `test/table_view_test.dart` checks that the generic table sorts each column in both directions and calls the row-tap callback. It also checks that the priority-patient table displays German status labels and sorts rows by status.

These tests separate domain-data guarantees from widget behavior. A failure in a measurement range points to the generator or its profile definitions; a failure in row order points to the column comparator or generic sorting logic.

== Current Scope and Limitations

The table currently displays generated demo data unless a list is injected by its parent. It is not connected to a patient repository or a Supabase query. The row-tap and “View All” callbacks currently open `NotImplementedDialog`, so they do not yet navigate to a patient record or a complete patient list. `TableView` initializes its page count from the initial row list; if the number of rows changes while the same table remains mounted, that count may need to be recalculated.

== Source Files

- `lib/widgets/dashboard/dashboard_priority_patients_table.dart` — patient-specific table, columns, localization mapping, and demo-data lifecycle.
- `lib/widgets/table_view.dart` — reusable typed table, sorting, horizontal scrolling, row taps, and pagination.
- `lib/models/priority_patient_row.dart` — typed row model.
- `lib/data/demo_patient_data_generator.dart` — deterministic patient and handover demo-data generation.
- `test/table_view_test.dart` and `test/demo_patient_data_generator_test.dart` — widget and generator tests.

= Real Time Document Boundary Detection
== Goal and User-Visible Behavior

The scanner detects a document in supported live camera frames and draws its four corners over the preview. The overlay follows the current camera frame and is briefly retained when one frame fails to detect the document, which reduces flicker. Pressing the shutter captures a still image, corrects its orientation and platform-specific mirroring, detects the document again, and transforms the quadrilateral into a rectangular image. The cropped result is shown for review in memory. Retake returns to the camera; Use Photo returns the processed image to the caller. The scanner itself does not save the image to a gallery or database.

Detection is deliberately tolerant of short breaks in an edge, such as a small obstruction, but a large obstruction or weak contrast can still prevent detection. The live guide helps positioning; the captured image is independently analyzed and can use recent live corners as a fallback.

== Camera Initialization and Lifecycle

`CameraScreen` owns a `CameraController` and observes application lifecycle changes. It prefers a back-facing camera when available, disables audio, and checks whether the selected controller supports image streaming. An initialization generation token prevents late asynchronous results from installing a controller after the screen has been interrupted or disposed. Leaving the resumed lifecycle state releases the controller; returning to the app initializes it again. Errors are mapped to localized messages with a retry action.

The controller requests `ResolutionPreset.ultraHigh` for still-image detail. Live analysis reduces frames before expensive image processing, so preview resolution and analysis resolution serve different purposes.

== Live Detection Pipeline

Each accepted camera frame is converted into a grayscale analysis frame, passed through the detector, and mapped back to source-frame coordinates for the overlay:

```text
CameraController image stream
  -> validate format and dimensions
  -> sample grayscale frame (maximum dimension 480)
  -> Gaussian blur
  -> Sobel gradients and Canny edge selection
  -> morphological closing
  -> connected components and contour tracing
  -> simplify contours and select a valid quadrilateral
  -> bright-region threshold fallback if edge detection fails
  -> rescale corners to the camera frame
  -> stabilize and paint the preview overlay
```

`_processCameraFrame` processes at most one frame at a time and ignores frames arriving within 150 ms of the previous accepted frame. This bounds CPU work to roughly 6.7 analyses per second at most; it does not promise a particular preview frame rate. The detector samples directly into the smaller grayscale buffer rather than first allocating a full-resolution grayscale image. Connected components share label and queue buffers instead of allocating a full image buffer for every component.

For sampled coordinates `(x_s, y_s)` and source dimensions `(W, H)`, the detector maps a corner back with independent scale factors:
#math.equation(block: true, $x = x_s (W - 1) / (W_s - 1), quad y = y_s (H - 1) / (H_s - 1)$)
The implementation guards a one-pixel sampled dimension by using a divisor of at least one. This keeps the overlay tied to the source image even though analysis runs at reduced resolution.

Successful corners are blended with the previous quadrilateral to damp small frame-to-frame movements. For each corresponding corner, the update is `p_t = 0.65 p_(t-1) + 0.35 p_detected`. If the average corner movement exceeds 20% of the frame diagonal, the new quadrilateral replaces the old one immediately; this avoids smoothing across a sudden, large change in framing. A detected quadrilateral may remain visible for up to 1.5 seconds after a missed frame. Only corners no older than two seconds are supplied as a capture fallback.

== Grayscale and Smoothing Mathematics

For YUV420 and NV21 frames, the first plane already stores luminance, so the scanner samples that plane and ignores chroma. For BGRA frames it computes a Rec. 601-style weighted luminance:
#math.equation(block: true, $Y approx 0.299 R + 0.587 G + 0.114 B approx (77 R + 150 G + 29 B) / 256$)
The integer coefficients sum to 256, so integer division can use a bit shift. Row stride and pixel stride are respected when reading camera planes. The resulting grayscale buffer is tightly packed in row-major order, with index `y * width + x` and values from 0 (black) to 255 (white).

Before edge detection, the grayscale image is blurred with the five-tap binomial kernel `[1, 4, 6, 4, 1]`, a discrete Gaussian approximation. In one dimension its normalized weights are the kernel divided by 16. The two-dimensional filter is separable: a horizontal pass followed by a vertical pass gives the same product kernel while requiring fewer operations than applying a full 5 by 5 kernel at every pixel. The combined normalization is 256; the code rounds before dividing. At image borders it reflects sample coordinates to avoid reading outside the buffer.

== Edge Detection, Gap Closing, and Contours

The Sobel operator estimates horizontal and vertical brightness changes by convolving each 3 by 3 neighborhood with derivative kernels. For image intensity `I`, the implementation obtains `G_x` and `G_y`, then uses the inexpensive L1 magnitude:
#math.equation(block: true, $M = abs(G_x) + abs(G_y)$)
This approximates the Euclidean gradient magnitude `sqrt(G_x^2 + G_y^2)` without a square root for every pixel. The gradient direction is `atan2(G_y, G_x)`. Canny-style non-maximum suppression keeps a response only when it is at least as large as its two neighbors along that direction. Hysteresis then marks responses at least 100 as strong and retains responses from 40 to 99 only when they connect to a strong response in the 8-neighborhood.

Small breaks in the binary edge map are joined by morphological closing: dilation followed by erosion with a 5 by 5 square neighborhood in the live detector. Dilation expands foreground edge pixels; erosion contracts the expanded set. The closing therefore bridges gaps smaller than the neighborhood while mostly restoring the original edge thickness. It cannot reliably recover a long or heavily occluded boundary.

The connected-component pass labels 8-connected foreground pixels, tracks each component's bounding box and area, and traces its boundary. Components below the configured minimum area are ignored. Candidate contours are simplified with the Douglas–Peucker method. Given a contour segment, the method keeps the point with the greatest perpendicular distance from the segment when that distance exceeds tolerance `epsilon`; it recursively applies the same test to the resulting segments. The detector tries tolerances from 0.5% to 7% of the contour bounding-box diagonal and looks for a four-point result. Anchoring closed contours at their top-left-most point makes simplification less dependent on where a tracing algorithm happened to start, including when part of an edge is missing.

Quadrilaterals are ordered as top-left, top-right, bottom-right, bottom-left. Edge-derived candidates must cover at least 5% of the analysis image, have sides at least 2% of its shorter dimension, and have interior angles between 20° and 160°. Among valid candidates, the largest area wins. The bright-region fallback raises the minimum area to 12% of the image. These geometric checks reject tiny components and degenerate shapes while allowing a document to be rotated or viewed obliquely.

If no edge contour qualifies, the detector builds a grayscale histogram and evaluates each possible threshold using Otsu's between-class variance. For threshold `t`, class weights `w_0, w_1` and class means `mu_0, mu_1` produce:
#math.equation(block: true, $sigma_b^2(t) = w_0(t) w_1(t) (mu_0(t) - mu_1(t))^2$)
The threshold maximizing this value separates two intensity groups as distinctly as possible. Pixels brighter than the selected threshold become foreground, and the same component and quadrilateral checks search for a sufficiently large document region. This fallback is useful for bright paper against a darker background, but low contrast or uneven lighting can still defeat it.

== Preview Coordinates and Windows Mirroring

The overlay receives corners in camera-frame coordinates and maps them into the preview rectangle, accounting for image dimensions, preview rotation, and mirroring. On Windows, the camera plugin mirrors the displayed texture even though the captured document should read normally. The preview is therefore flipped horizontally for a readable view and the overlay is transformed consistently. The captured still is also flipped horizontally before detection and warping. Other platforms use their camera orientation and front-camera behavior as reported by the controller. These platform-specific paths are important because preview pixels, streamed frames, and still photos do not necessarily share the same orientation.

== Still Capture and Perspective Rectification

The shutter prevents overlapping captures, obtains the still image, and sends its bytes to `processCapturedDocument` on a worker isolate via `compute`. The processor decodes the image, applies EXIF orientation, corrects Windows mirroring when needed, and creates a detection copy whose longest side is at most 1000 pixels. Detection runs on this bounded copy. Detected corners are rescaled to the full-resolution oriented image. If still-image detection fails, fresh live-preview corners are scaled from frame coordinates to still-image coordinates. If neither source yields usable corners, the oriented original is returned instead of a failed crop.

Perspective correction maps the four detected source corners to the corners of a rectangle. A planar projective transformation (homography) is a 3 by 3 matrix `H`, defined up to scale. With its last coefficient fixed to 1, each source point `(x,y)` and destination point `(u,v)` gives two linear equations:
#math.equation(block: true, $u = (h_0 x + h_1 y + h_2) / (h_6 x + h_7 y + 1), quad v = (h_3 x + h_4 y + h_5) / (h_6 x + h_7 y + 1)$)
Four point pairs provide eight equations for the eight unknown coefficients. The implementation solves this system with Gaussian elimination and partial pivoting, rejecting a near-zero pivot because it indicates degenerate or numerically unstable point geometry.

The output width is the larger of the top and bottom edge lengths; its height is the larger of the left and right edge lengths. For each output pixel, the processor applies the inverse homography to find the corresponding floating-point source coordinate. Inverse mapping visits every destination pixel and avoids holes that can occur when scattering source pixels forward. Bilinear interpolation combines the four neighboring source pixels. If the fractional source position is `(a,b)`, the color is the weighted sum of its top-left, top-right, bottom-left and bottom-right neighbors with weights `(1-a)(1-b)`, `a(1-b)`, `(1-a)b`, and `ab` respectively. The resulting image is encoded as JPEG and shown using in-memory bytes; permanent storage is outside this scanner flow.

== Tests, Verification, and Limitations

The scanner tests cover grayscale conversion and camera-plane strides, sampled-frame dimensions, edge and contour behavior, short edge gaps and an interruption resembling a finger crossing a boundary, quadrilateral detection, perspective transforms, captured-image orientation and fallback cropping, and camera-screen behavior. These automated tests use controlled inputs; they do not establish recognition rates, FPS on a particular PC, or performance across physical cameras. Hardware verification is still needed for each camera plugin and device format.

The pipeline is CPU-based and intentionally analyzes reduced live frames. Detection can still fail with severe occlusion, weak document/background contrast, glare, motion blur, unusual document shapes, or very poor lighting. In those cases the overlay can disappear after its short retention period, and capture may show the full oriented photo when there are no usable detected or recent fallback corners. Current output is an in-memory review result, not a persisted document.

== Source Files and Tests

- `lib/screens/scanner/camera_screen.dart` — camera selection and lifecycle, frame throttle, corner stabilization, overlay, capture and review flow.
- `lib/screens/scanner/camera_screen_widgets.dart` — camera messages, preview overlay and corner painter.
- `lib/core/document_scanner/document_scanner_pipeline.dart` — live frame sampling, detection sequence and coordinate rescaling.
- `lib/core/document_scanner/processing/image_helper.dart` and `gaussian_blur.dart` — camera plane sampling, grayscale conversion and separable blur.
- `lib/core/document_scanner/processing/edge_detection.dart` — Sobel gradients, Canny-style selection and morphological closing.
- `lib/core/document_scanner/processing/contour_detector.dart` and `contour_simplifier.dart` — connected components, boundary tracing and Douglas–Peucker simplification.
- `lib/core/document_scanner/processing/quadrilateral_detector.dart` — candidate ordering, geometry checks and selection.
- `lib/core/document_scanner/processing/thresholding.dart` — adaptive threshold utilities; the live pipeline's bright-region fallback uses Otsu threshold selection in `document_scanner_pipeline.dart`.
- `lib/core/document_scanner/processing/captured_image_processor.dart` and `perspective_transform.dart` — in-memory still-image processing, homography and perspective warp.
- `lib/core/document_scanner/document_scanner.dart` — scanner processing exports.
- `lib/models/contour.dart`, `document_corners.dart`, and `sobel_result.dart` — typed contour, corner and gradient data.
- `test/core/` scanner tests — detector, edge closing, image helpers and captured-image processor.
- `test/camera_screen_test.dart` — camera screen behavior.

= OCR (Optical Character Recognition)

== Goal and User-Visible Behavior

The goal of the OCR component is to extract text from images of documents, such as scanned pages or photos of text. The user-visible behavior includes the ability to recognize and extract text from various sources, including printed materials, handwritten notes, and digital images.

== The Theory behind OCR

=== The Basics

OCR (Optical Character Recognition) is a technology that converts text on pictures to machine-encoded text.

In simple terms, OCR consists of five major steps:

#align(center)[
```pintora
activityDiagram
  :Image Preprocessing;
  :Text Detection;
  :Character Segmentation;
  :Character Recognition;
  :Post-processing;
```
]

These phases build upon each other to produce accurate text recognition. The preprocessing step prepares the image for analysis, while text detection identifies areas of interest. Character segmentation isolates individual characters, which are then recognized using machine learning models. Finally, post-processing refines the output to improve accuracy and readability.

=== Preprocessing

Preprocessing is a crucial step in OCR that involves preparing the input image for further analysis. This step includes several techniques to enhance the quality of the image and make it suitable for text recognition. 

Typical preprocessing techniques include:
- *Grayscale Conversion*: Converting the image to grayscale simplifies the data and reduces computational complexity.
- *Noise Reduction*: Applying filters to remove noise and improve the clarity of the text.
- *Image Enhancement*: Adjusting the brightness, contrast, and sharpness of the image to improve text visibility.
- *Deskewing*: Correcting any skew or rotation in the image to align the text properly.
- *Morphological Operations*: Applying operations such as dilation and erosion to enhance the structure of the text and remove small artifacts.
- *Binarization*: Converting the image to a binary format (black and white) to facilitate text detection and segmentation.

=== Text Detection

Text detection is the process of identifying regions in the image that contain text. This step is essential for isolating the areas of interest and reducing the amount of data that needs to be processed in subsequent steps.

Modern Systems often use deep learning-based methods for text detection, such as Convolutional Neural Networks (CNNs) or Region-based CNNs (R-CNNs). These models can accurately detect text regions even in complex backgrounds and varying lighting conditions.

They learn to recognize patterns and features associated with text, allowing them to distinguish text from non-text areas effectively.

=== Segmentation

Segmentation is the process of dividing the detected text regions into individual characters or words. This step is crucial for accurate character recognition, as it allows the OCR system to analyze each character separately.

Traditionally, segmentation can be differed in three ways:
- *Character Segmentation*: Isolating individual characters from the text regions. This can be challenging for cursive or connected text, where characters may overlap or touch each other.
- *Word Segmentation*: Dividing the text regions into words, which can be useful for languages with clear word boundaries.
- *Line Segmentation*: Separating the text into lines, which can help in maintaining the structure and layout of the original document.

However, for a classical OCR-Pipeline, this can look like this:

- *Whole Document*
- *Lines*
- *Words*
- *Single Characters*

Modern OCR-systems do not need to segment the text into individual characters, as they can recognize entire words or lines of text using deep learning models. This approach can improve accuracy and reduce the complexity of the OCR process.

=== Character Recognition

Character recognition is the core step of OCR, where the isolated characters or words are analyzed and converted into machine-encoded text. This step involves using machine learning models, such as neural networks, to classify the characters based on their visual features.

Older OCR systems relied on template matching or feature extraction methods for character recognition. However, modern OCR systems use deep learning models, such as Convolutional Neural Networks (CNNs) or Recurrent Neural Networks (RNNs), which can learn complex patterns and variations in character shapes.

=== Post-processing

Post-processing is the final step in the OCR pipeline, where the recognized text is refined and corrected to improve accuracy and readability. This step may involve several techniques, such as:
- *Spell Checking*: Correcting any spelling errors in the recognized text using dictionaries or language models.
- *Grammar Checking*: Ensuring that the recognized text follows proper grammar rules and sentence structure.
- *Date-recognition*: Identifying and formatting dates in the recognized text.
- *Contextual Analysis*: Using context and semantic information to resolve ambiguities and improve the overall quality of the recognized text.

== Live Detection and Recognition Pipeline

The live detection and recognition pipeline integrates the document scanner with the OCR component to provide real-time text extraction from live camera feeds.

```
Stabilized image corners from document scanner
  -> sample grayscale image
  -> Gaussian blur
  -> Noise Reduction
  -> Image Enhancement
  -> Tresholding
  -> Deskewing
  -> Morphological Operations
  -> Contrast Enhancement
```

== Source Files and Tests
- 'ml/ocr/ocr/config/charset.py' - Character set configuration for OCR