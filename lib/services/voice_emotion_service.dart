import 'dart:typed_data';

import '../models/emotion_result.dart';
import 'emotion_api_service.dart';

class VoiceEmotionService {
  final EmotionApiService _api;

  VoiceEmotionService({EmotionApiService? api})
      : _api = api ?? EmotionApiService();

  Future<EmotionResult> analyze(
    Uint8List audioBytes, {
    required String filename,
  }) =>
      _api.predictAudio(audioBytes, filename: filename);
}