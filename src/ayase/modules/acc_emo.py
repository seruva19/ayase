"""Talking-head target emotion accuracy over frames with a detected face."""

import logging

import numpy as np

from ayase.config import download_model_file, resolve_assets_url
from ayase.image import sample_frames
from ayase.models import QualityMetrics
from ayase.pipeline import PipelineModule

logger = logging.getLogger(__name__)

_DETECTOR = "https://huggingface.co/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx"
_CLASSIFIER = "https://huggingface.co/opencv/facial_expression_recognition/resolve/b473270576eabddaacffd08adb4bed27b3fc54e6/facial_expression_recognition_mobilefacenet_2022july.onnx"
_LABELS = ("angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised")
_ALIASES = {"anger": "angry", "fear": "fearful", "happiness": "happy", "sadness": "sad",
            "surprise": "surprised", "disgusted": "disgust"}
_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                      [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


class AccEmoModule(PipelineModule):
    name = "acc_emo"
    implementation_status = "approximate"
    implementation_notes = "Classifies the largest detected face using YuNet and the seven-class Progressive Teacher model."
    implementation_review = "Pretrained model revisions and class order checked against the OpenCV Zoo release."
    description = "Talking-head target expression accuracy"
    provenance = "adapted"
    sources = {"acc_emo": "EAT, https://arxiv.org/abs/2309.04946 and OpenCV Zoo Progressive Teacher expression classification."}
    deviations = {"acc_emo": "Uses Progressive Teacher on seven expressions. For unlabelled pairs, compares detected faces at corresponding uniformly sampled positions."}
    default_config = {"subsample": 16}
    metric_info = {"acc_emo": "Fraction of matched target expressions among evaluable face frames."}
    metric_groups = {"acc_emo": "face"}
    models = [{"id": "opencv/face_detection_yunet", "type": "huggingface", "url": _DETECTOR},
              {"id": "opencv/facial_expression_recognition", "type": "huggingface", "url": _CLASSIFIER}]

    def setup(self):
        if self.test_mode:
            return
        import cv2

        def fetch(url, checksum):
            return str(download_model_file(
                "acc_emo/" + url.rsplit("/", 1)[1], resolve_assets_url(url, self.config),
                self.config.get("models_dir", "models"), sha256=checksum,
            ))

        detector = fetch(_DETECTOR, "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4")
        classifier = fetch(_CLASSIFIER, "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9")
        self._detector = cv2.FaceDetectorYN.create(detector, "", (320, 320))
        self._classifier = cv2.dnn.readNet(classifier)

    def _labels(self, path):
        import cv2
        from skimage.transform import SimilarityTransform

        labels = []
        for frame in sample_frames(path, max_frames=self.config["subsample"], color="bgr"):
            self._detector.setInputSize((frame.shape[1], frame.shape[0]))
            _, faces = self._detector.detect(frame)
            label = None
            if faces is not None and len(faces):
                face = max(faces, key=lambda box: box[2] * box[3])
                points = face[4:14].reshape(5, 2)
                transform = SimilarityTransform()
                if transform.estimate(points, _TEMPLATE):
                    crop = cv2.warpAffine(frame, transform.params[:2], (112, 112))
                    blob = cv2.dnn.blobFromImage(crop, 1/127.5, mean=(127.5,)*3, swapRB=True)
                    self._classifier.setInput(blob)
                    label = _LABELS[int(np.argmax(self._classifier.forward()))]
            labels.append(label)
        return labels

    def process(self, sample):
        if getattr(self, "_classifier", None) is None:
            return sample
        try:
            target = sample.metadata.get("expected_emotion", sample.metadata.get("emotion_label"))
            if target is None and sample.reference_path is None:
                return sample
            labels = self._labels(sample.path)
            if target is not None:
                target = str(target).strip().lower()
                target = _ALIASES.get(target, target)
                if target not in _LABELS:
                    return sample
                expected = [target] * len(labels)
            else:
                expected = self._labels(sample.reference_path)
                if len(expected) == 1:
                    expected *= len(labels)
                if len(expected) != len(labels):
                    return sample
            matches = [a == b for a, b in zip(labels, expected) if a is not None and b is not None]
            if matches:
                if sample.quality_metrics is None:
                    sample.quality_metrics = QualityMetrics()
                sample.quality_metrics.acc_emo = float(np.mean(matches))
        except Exception as exc:
            logger.warning("Emotion classification failed for %s: %s", sample.path, exc)
        return sample
