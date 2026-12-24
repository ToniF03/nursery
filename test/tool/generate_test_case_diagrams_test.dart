import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import '../../tool/generate_test_case_diagrams.dart';

void main() {
  test('extracts test and widget-test titles while ignoring comments', () {
    const source = '''
      // test('commented out', () {});
      final example = "test('inside a string', () {})";
      test(r'handles < and & safely', () {});
      testWidgets(
        "shows the expected view",
        (tester) async {},
      );
    ''';

    final cases = extractTestCases(source, sourcePath: 'sample_test.dart');

    expect(cases.map((testCase) => testCase.title), [
      'handles < and & safely',
      'shows the expected view',
    ]);
    expect(cases.map((testCase) => testCase.kind), ['test', 'testWidgets']);
  });

  test('reports non-literal test names with their source line', () {
    expect(
      () => extractTestCases('''
        void main() {
          test(description, () {});
        }
        ''', sourcePath: 'sample_test.dart'),
      throwsA(
        isA<FormatException>().having(
          (error) => error.message,
          'message',
          allOf(contains('sample_test.dart'), contains(':2:')),
        ),
      ),
    );
  });

  test('lists generated diagram filenames in JSON', () {
    const fileNames = ['test_case_diagrams_1.svg', 'test_case_diagrams_2.svg'];

    expect(jsonDecode(buildTestCaseDiagramManifest(fileNames)), fileNames);
  });

  test('builds a page with a filename root and complete tree paths', () {
    final svg = buildTestCasePageSvg([
      [
        const TestFileDiagram(
          fileName: 'core/sample_test.dart',
          cases: [
            TestCase(title: 'reads <data> & validates it', kind: 'test'),
            TestCase(title: 'renders the result', kind: 'testWidgets'),
          ],
        ),
      ],
    ]);

    expect(svg, contains('width="166mm" height="247mm"'));
    expect('>sample_test.dart</text>'.allMatches(svg), hasLength(1));
    expect(svg, isNot(contains('class="diagram-title"')));
    expect(svg, contains('reads &lt;data&gt; &amp; validates it'));
    expect(svg, contains('renders the result'));
    expect('class="case-node"'.allMatches(svg), hasLength(2));
    expect('class="connection"'.allMatches(svg), hasLength(3));
    expect(svg, contains('M756 150 H776 V514'));
    expect(svg, contains('M776 360 H756'));
    expect(svg, contains('M776 514 H756'));
  });

  test('packs trees from multiple files onto the minimum number of pages', () {
    final diagrams = List.generate(
      13,
      (index) => TestFileDiagram(
        fileName: 'file_$index.dart',
        cases: [TestCase(title: 'case $index', kind: 'test')],
      ),
    );

    final pages = packTestCaseDiagrams(diagrams);

    expect(pages, hasLength(2));
    expect(
      pages.expand((page) => page).expand((column) => column),
      hasLength(13),
    );
    expect(pages.first, hasLength(2));
  });
}
