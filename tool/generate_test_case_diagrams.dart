import 'dart:convert';
import 'dart:io';

const _pageWidth = 1660;
const _pageHeight = 2470;
const _pageMargin = 80.0;
const _columnGap = 36.0;
const _columnCount = 2;
const _panelWidth = (_pageWidth - _pageMargin * 2 - _columnGap) / 2;
const _nodeX = 16.0;
const _nodeWidth = _panelWidth - 72.0;
const _caseX = _nodeX;
const _caseWidth = _nodeWidth;
const _branchX = _nodeX + _nodeWidth + 20.0;
const _rootHeight = 140.0;
const _treeTop = _rootHeight + 76.0;
const _caseGap = 26.0;
const _graphGap = 36.0;
const _caseTitleWrapLength = 42;

void main(List<String> arguments) {
  final root = Directory.current.path;
  final testDirectory = arguments.isNotEmpty
      ? Directory(arguments.first)
      : Directory('$root/test');
  final outputDirectory = arguments.length > 1
      ? Directory(arguments[1])
      : Directory('$root/assets/images/test_cases');

  if (arguments.length > 2) {
    stderr.writeln(
      'Usage: dart run tool/generate_test_case_diagrams.dart '
      '[test-directory] [output-directory]',
    );
    exitCode = 64;
    return;
  }
  if (!testDirectory.existsSync()) {
    stderr.writeln('Test directory not found: ${testDirectory.path}');
    exitCode = 1;
    return;
  }

  final testFiles =
      testDirectory
          .listSync(recursive: true)
          .whereType<File>()
          .where((file) => file.path.endsWith('_test.dart'))
          .toList()
        ..sort((first, second) => first.path.compareTo(second.path));
  if (testFiles.isEmpty) {
    stderr.writeln('No *_test.dart files found in ${testDirectory.path}');
    exitCode = 1;
    return;
  }

  final diagrams = <TestFileDiagram>[];
  var totalCases = 0;
  try {
    for (final file in testFiles) {
      final relativePath = _relativePath(file.path, testDirectory.path);
      final cases = extractTestCases(
        file.readAsStringSync(),
        sourcePath: relativePath,
      );
      if (cases.isEmpty) {
        stderr.writeln(
          'No test() or testWidgets() cases found in $relativePath',
        );
        continue;
      }
      diagrams.add(TestFileDiagram(fileName: relativePath, cases: cases));
      totalCases += cases.length;
    }
  } on FormatException catch (error) {
    stderr.writeln('Could not generate test-case diagrams: ${error.message}');
    exitCode = 1;
    return;
  }

  if (diagrams.isEmpty) {
    stderr.writeln('No test cases found in ${testDirectory.path}');
    exitCode = 1;
    return;
  }

  late final List<List<List<TestFileDiagram>>> pages;
  late final List<String> pageSvgs;
  try {
    pages = packTestCaseDiagrams(diagrams);
    pageSvgs = pages.map(buildTestCasePageSvg).toList();
  } on FormatException catch (error) {
    stderr.writeln('Could not lay out test-case diagrams: ${error.message}');
    exitCode = 1;
    return;
  }
  outputDirectory.createSync(recursive: true);
  _clearGeneratedDiagrams(outputDirectory);
  final pageFileNames = <String>[];
  for (var index = 0; index < pages.length; index++) {
    final fileName = 'test_case_diagrams_${index + 1}.svg';
    final outputFile = File(
      '${outputDirectory.path}${Platform.pathSeparator}$fileName',
    );
    outputFile.writeAsStringSync(pageSvgs[index]);
    pageFileNames.add(fileName);
    final pageDiagrams = pages[index].expand((column) => column).toList();
    final pageCases = pageDiagrams.fold<int>(
      0,
      (total, diagram) => total + diagram.cases.length,
    );
    final fileLabel = pageDiagrams.length == 1 ? 'test file' : 'test files';
    final caseLabel = pageCases == 1 ? 'test case' : 'test cases';
    stdout.writeln(
      'Generated ${outputFile.path} '
      '(${pageDiagrams.length} $fileLabel, $pageCases $caseLabel)',
    );
  }
  final manifestFile = File(
    '${outputDirectory.path}${Platform.pathSeparator}'
    'test_case_diagrams.json',
  );
  manifestFile.writeAsStringSync(buildTestCaseDiagramManifest(pageFileNames));
  stdout.writeln('Generated image manifest ${manifestFile.path}.');
  stdout.writeln(
    'Generated ${pages.length} diagrams from ${diagrams.length} test files '
    'for $totalCases test cases.',
  );
}

String buildTestCaseDiagramManifest(List<String> fileNames) =>
    '${const JsonEncoder.withIndent('  ').convert(fileNames)}\n';

List<TestCase> extractTestCases(String source, {required String sourcePath}) {
  final cases = <TestCase>[];
  var index = 0;

  while (index < source.length) {
    index = _skipTrivia(source, index);
    if (index >= source.length) break;

    final stringStart = _stringStart(source, index);
    if (stringStart != null) {
      index = _readString(source, stringStart).end;
      continue;
    }
    if (!_isIdentifierStart(source.codeUnitAt(index))) {
      index++;
      continue;
    }

    final identifierStart = index;
    index++;
    while (index < source.length &&
        _isIdentifierPart(source.codeUnitAt(index))) {
      index++;
    }
    final kind = source.substring(identifierStart, index);
    if (kind != 'test' && kind != 'testWidgets') continue;

    final openParen = _skipTrivia(source, index);
    if (openParen >= source.length || source[openParen] != '(') continue;
    final titleStart = _skipTrivia(source, openParen + 1);
    final titleStringStart = _stringStart(source, titleStart);
    if (titleStringStart == null) {
      final line = _lineNumber(source, identifierStart);
      throw FormatException(
        '$sourcePath:$line: $kind() needs a string-literal description.',
      );
    }
    cases.add(
      TestCase(title: _readString(source, titleStringStart).value, kind: kind),
    );
  }
  return cases;
}

List<List<List<TestFileDiagram>>> packTestCaseDiagrams(
  List<TestFileDiagram> diagrams,
) {
  final sortedDiagrams = diagrams.toList()
    ..sort((first, second) {
      final heightComparison = _TestFileTreeLayout.from(
        second,
      ).height.compareTo(_TestFileTreeLayout.from(first).height);
      return heightComparison != 0
          ? heightComparison
          : first.fileName.compareTo(second.fileName);
    });
  final columns = <List<TestFileDiagram>>[];
  final columnHeights = <double>[];
  const usableHeight = _pageHeight - _pageMargin * 2;

  for (final diagram in sortedDiagrams) {
    final height = _TestFileTreeLayout.from(diagram).height;
    if (height > usableHeight) {
      throw FormatException(
        'The test tree for ${diagram.fileName} is too tall for an A4 page.',
      );
    }
    var columnIndex = -1;
    for (var index = 0; index < columnHeights.length; index++) {
      final gap = columns[index].isEmpty ? 0 : _graphGap;
      if (columnHeights[index] + gap + height <= usableHeight) {
        columnIndex = index;
        break;
      }
    }

    if (columnIndex < 0) {
      columns.add([diagram]);
      columnHeights.add(height);
    } else {
      columns[columnIndex].add(diagram);
      columnHeights[columnIndex] += _graphGap + height;
    }
  }

  for (final column in columns) {
    column.sort((first, second) => first.fileName.compareTo(second.fileName));
  }

  final pages = <List<List<TestFileDiagram>>>[];
  for (var index = 0; index < columns.length; index += _columnCount) {
    final end = index + _columnCount < columns.length
        ? index + _columnCount
        : columns.length;
    pages.add(columns.sublist(index, end));
  }
  return pages;
}

String buildTestCasePageSvg(List<List<TestFileDiagram>> columns) {
  if (columns.isEmpty || columns.length > _columnCount) {
    throw ArgumentError.value(
      columns,
      'columns',
      'Must contain one or two columns.',
    );
  }

  final buffer = StringBuffer()
    ..writeln(
      '<svg xmlns="http://www.w3.org/2000/svg" '
      'width="166mm" height="247mm" '
      'viewBox="0 0 $_pageWidth $_pageHeight">',
    )
    ..writeln(_svgStyle())
    ..writeln(
      '  <rect class="background" x="0" y="0" '
      'width="$_pageWidth" height="$_pageHeight"/>',
    );

  for (var columnIndex = 0; columnIndex < columns.length; columnIndex++) {
    final column = columns[columnIndex];
    final x = _pageMargin + columnIndex * (_panelWidth + _columnGap);
    var y = _pageMargin;
    for (final diagram in column) {
      final layout = _TestFileTreeLayout.from(diagram);
      _writeTestFileTree(buffer, layout, x, y);
      y += layout.height + _graphGap;
    }
  }

  buffer.writeln('</svg>');
  return buffer.toString().trimRight();
}

void _writeTestFileTree(
  StringBuffer buffer,
  _TestFileTreeLayout layout,
  double offsetX,
  double offsetY,
) {
  final rootX = offsetX + _nodeX;
  final caseX = offsetX + _caseX;
  final branchX = offsetX + _branchX;
  final lastCenter =
      offsetY + layout.caseYPositions.last + layout.cardHeights.last / 2;
  buffer.writeln(
    '  <path class="connection" d="M${_n(rootX + _nodeWidth)} '
    '${_n(offsetY + _rootHeight / 2)} H${_n(branchX)} '
    'V${_n(lastCenter)}"/>',
  );
  for (var index = 0; index < layout.diagram.cases.length; index++) {
    final center =
        offsetY + layout.caseYPositions[index] + layout.cardHeights[index] / 2;
    buffer.writeln(
      '  <path class="connection" d="M${_n(branchX)} '
      '${_n(center)} H${_n(caseX + _caseWidth)}"/>',
    );
  }

  _writeNode(
    buffer,
    x: rootX,
    y: offsetY,
    width: _nodeWidth,
    height: _rootHeight,
    className: 'root-node',
    title: layout.diagram.fileName.split('/').last,
    subtitle:
        '${layout.diagram.cases.length} '
        '${layout.diagram.cases.length == 1 ? 'test case' : 'test cases'}',
  );
  for (var index = 0; index < layout.diagram.cases.length; index++) {
    _writeCaseNode(
      buffer,
      testCase: layout.diagram.cases[index],
      number: index + 1,
      x: caseX,
      y: offsetY + layout.caseYPositions[index],
      height: layout.cardHeights[index],
      lines: layout.labels[index],
    );
  }
}

class TestCase {
  const TestCase({required this.title, required this.kind});

  final String title;
  final String kind;
}

class TestFileDiagram {
  const TestFileDiagram({required this.fileName, required this.cases});

  final String fileName;
  final List<TestCase> cases;
}

class _TestFileTreeLayout {
  _TestFileTreeLayout._({
    required this.diagram,
    required this.labels,
    required this.cardHeights,
    required this.caseYPositions,
    required this.height,
  });

  factory _TestFileTreeLayout.from(TestFileDiagram diagram) {
    if (diagram.cases.isEmpty) {
      throw ArgumentError.value(
        diagram.cases,
        'cases',
        'Must contain test cases.',
      );
    }
    final labels = diagram.cases
        .map((testCase) => _wrapLabel(testCase.title, _caseTitleWrapLength))
        .toList();
    final cardHeights = labels.map(_caseCardHeight).toList();
    final caseYPositions = <double>[];
    var nextY = _treeTop;
    for (final cardHeight in cardHeights) {
      caseYPositions.add(nextY);
      nextY += cardHeight + _caseGap;
    }
    return _TestFileTreeLayout._(
      diagram: diagram,
      labels: labels,
      cardHeights: cardHeights,
      caseYPositions: caseYPositions,
      height: nextY - _caseGap,
    );
  }

  final TestFileDiagram diagram;
  final List<List<String>> labels;
  final List<double> cardHeights;
  final List<double> caseYPositions;
  final double height;
}

double _caseCardHeight(List<String> lines) {
  final height = lines.length * 30 + 74;
  return height < 128 ? 128.0 : height.toDouble();
}

_StringLiteral _readString(String source, int quoteIndex) {
  final quote = source[quoteIndex];
  final triple = source.startsWith('$quote$quote$quote', quoteIndex);
  final delimiterLength = triple ? 3 : 1;
  final delimiter = List.filled(delimiterLength, quote).join();
  final value = StringBuffer();
  var index = quoteIndex + delimiterLength;
  final raw =
      quoteIndex > 0 &&
      (source[quoteIndex - 1] == 'r' || source[quoteIndex - 1] == 'R');

  while (index < source.length) {
    if (source.startsWith(delimiter, index)) {
      return _StringLiteral(value.toString(), index + delimiterLength);
    }
    final character = source[index];
    if (!raw && character == r'\' && index + 1 < source.length) {
      index++;
      final escaped = source[index];
      value.write(switch (escaped) {
        'n' => '\n',
        'r' => '\r',
        't' => '\t',
        r'\' => r'\',
        "'" => "'",
        '"' => '"',
        r'$' => r'$',
        _ => '\\$escaped',
      });
      index++;
      continue;
    }
    value.write(character);
    index++;
  }
  throw FormatException(
    'Unterminated string literal at line ${_lineNumber(source, quoteIndex)}.',
  );
}

class _StringLiteral {
  const _StringLiteral(this.value, this.end);

  final String value;
  final int end;
}

int _skipTrivia(String source, int index) {
  var cursor = index;
  while (cursor < source.length) {
    if (_isWhitespace(source.codeUnitAt(cursor))) {
      cursor++;
    } else if (source.startsWith('//', cursor)) {
      final lineEnd = source.indexOf('\n', cursor + 2);
      return lineEnd < 0 ? source.length : _skipTrivia(source, lineEnd + 1);
    } else if (source.startsWith('/*', cursor)) {
      var depth = 1;
      cursor += 2;
      while (cursor < source.length && depth > 0) {
        if (source.startsWith('/*', cursor)) {
          depth++;
          cursor += 2;
        } else if (source.startsWith('*/', cursor)) {
          depth--;
          cursor += 2;
        } else {
          cursor++;
        }
      }
    } else {
      break;
    }
  }
  return cursor;
}

int? _stringStart(String source, int index) {
  if (index >= source.length) return null;
  final character = source[index];
  if (character == "'" || character == '"') return index;
  if ((character == 'r' || character == 'R') &&
      index + 1 < source.length &&
      (source[index + 1] == "'" || source[index + 1] == '"')) {
    return index + 1;
  }
  return null;
}

void _writeNode(
  StringBuffer buffer, {
  required double x,
  required double y,
  required double width,
  required double height,
  required String className,
  required String title,
  required String subtitle,
}) {
  buffer.writeln(
    '    <rect class="$className" x="${_n(x)}" y="${_n(y)}" '
    'width="${_n(width)}" height="${_n(height)}" rx="18"/>',
  );
  buffer.writeln(
    '    <text class="root-title" x="${_n(x + 40)}" y="${_n(y + 58)}">'
    '${_escape(title)}</text>',
  );
  buffer.writeln(
    '    <text class="root-subtitle" x="${_n(x + 40)}" '
    'y="${_n(y + 100)}">${_escape(subtitle)}</text>',
  );
}

void _writeCaseNode(
  StringBuffer buffer, {
  required TestCase testCase,
  required int number,
  required double x,
  required double y,
  required double height,
  required List<String> lines,
}) {
  buffer.writeln(
    '    <rect class="case-node" x="${_n(x)}" y="${_n(y)}" '
    'width="${_n(_caseWidth)}" height="${_n(height)}" rx="14"/>',
  );
  buffer.writeln(
    '    <text class="case-kind" x="${_n(x + 28)}" '
    'y="${_n(y + 34)}">Test case $number - ${_escape(testCase.kind)}</text>',
  );
  for (var index = 0; index < lines.length; index++) {
    buffer.writeln(
      '    <text class="case-title" x="${_n(x + 28)}" '
      'y="${_n(y + 76 + index * 30)}">'
      '${_escape(lines[index])}</text>',
    );
  }
}

String _relativePath(String filePath, String directoryPath) {
  final prefix = directoryPath.endsWith(Platform.pathSeparator)
      ? directoryPath
      : '$directoryPath${Platform.pathSeparator}';
  return filePath.substring(prefix.length).replaceAll(r'\', '/');
}

void _clearGeneratedDiagrams(Directory outputDirectory) {
  final generatedName = RegExp(r'^(?:.+_test|test_case_diagrams_\d+)\.svg$');
  for (final file in outputDirectory.listSync().whereType<File>()) {
    final name = file.uri.pathSegments.last;
    if (generatedName.hasMatch(name)) {
      file.deleteSync();
    }
  }
}

int _lineNumber(String source, int offset) =>
    '\n'.allMatches(source.substring(0, offset)).length + 1;

List<String> _wrapLabel(String value, int maxLength) {
  final words = value.split(RegExp(r'\s+'));
  final lines = <String>[];
  var current = '';
  for (final word in words) {
    if (current.isNotEmpty && current.length + word.length + 1 > maxLength) {
      lines.add(current);
      current = '';
    }
    current = current.isEmpty ? word : '$current $word';
  }
  if (current.isNotEmpty) lines.add(current);
  return lines.isEmpty ? [''] : lines;
}

bool _isIdentifierStart(int character) =>
    character == 95 ||
    character == 36 ||
    character >= 65 && character <= 90 ||
    character >= 97 && character <= 122;

bool _isIdentifierPart(int character) =>
    _isIdentifierStart(character) || character >= 48 && character <= 57;

bool _isWhitespace(int character) =>
    character == 9 || character == 10 || character == 13 || character == 32;

String _n(double value) => value == value.roundToDouble()
    ? value.toInt().toString()
    : value.toStringAsFixed(1);

String _escape(String value) => value
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');

String _svgStyle() => '''
  <style>
    .background { fill: #f7f9fc; }
    .root-node { fill: #4a9b9b; }
    .root-title { fill: #ffffff; font: 700 26px Arial, sans-serif; }
    .root-subtitle { fill: #ffffff; font: 19px Arial, sans-serif; }
    .case-node { fill: #ffffff; stroke: #4a9b9b; stroke-width: 3; }
    .case-kind { fill: #66757a; font: 16px Arial, sans-serif; }
    .case-title { fill: #1f2328; font: 21px Arial, sans-serif; }
    .connection { fill: none; stroke: #66757a; stroke-width: 3; }
  </style>
''';
