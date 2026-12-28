import '../models/emotion_result.dart';
import 'emotion_api_service.dart';

class TextEmotionService {
  final EmotionApiService _api;

  TextEmotionService({EmotionApiService? api})
      : _api = api ?? EmotionApiService();

  Future<EmotionResult> analyze(String text) => _api.predictText(text);
}