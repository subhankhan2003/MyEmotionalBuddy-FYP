import 'dart:typed_data';

import '../models/emotion_result.dart';
import 'emotion_api_service.dart';

class FaceEmotionService {
  final EmotionApiService _api;

  FaceEmotionService({EmotionApiService? api})
      : _api = api ?? EmotionApiService();

  Future<EmotionResult> analyze(
    Uint8List imageBytes, {
    required String filename,
  }) =>
      _api.predictImage(imageBytes, filename: filename);
}