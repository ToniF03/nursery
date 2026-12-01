import 'dart:typed_data';

class SobelResult {
  final Int16List gx;
  final Int16List gy;
  final Uint16List magnitude;

  const SobelResult({
    required this.gx,
    required this.gy,
    required this.magnitude,
  });
}
