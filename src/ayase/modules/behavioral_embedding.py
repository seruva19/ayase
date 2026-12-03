"""Cosine distance between speaker motion descriptors."""

import numpy as np

from ._face_motion import FaceMotionModule, correlations, similarity


class BehavioralEmbeddingModule(FaceMotionModule):
    name = "behavioral_embedding"
    description = "Cosine distance between speaker motion descriptors"
    implementation_status = "approximate"
    implementation_notes = "Uses observed blendshape and head-pose derivatives and correlation statistics in place of a learned speaker embedding."
    implementation_review = "Validated on decoded video in Colab with pretrained parameters."
    provenance = "adapted"
    deviations = {"*": implementation_notes}
    sources = {
        "behavioral_embedding_distance": "behavioral biometric embedding, Agarwal et al. (https://arxiv.org/abs/2004.14491)",
    }
    metric_info = {"behavioral_embedding_distance": "Cosine distance between speaker motion descriptors (lower is closer)."}
    metric_groups = {"behavioral_embedding_distance": "face"}

    @staticmethod
    def descriptor(trajectory):
        times, values, fps = trajectory
        continuous = np.diff(times) < 1.5 / fps
        speed = np.diff(values, axis=0) / np.diff(times)[:, None]
        acceleration = np.diff(speed, axis=0)[continuous[1:] & continuous[:-1]] * fps
        velocity = speed[continuous]
        if not len(acceleration) or not len(velocity):
            raise ValueError("Insufficient consecutive face detections")
        corr = correlations(values)
        return np.r_[np.abs(velocity).mean(axis=0), velocity.std(axis=0),
                     np.abs(acceleration).mean(axis=0), acceleration.std(axis=0),
                     np.quantile(corr, [0, .25, .5, .75, 1])]

    def compare(self, left, right):
        cosine = similarity(self.descriptor(left), self.descriptor(right))
        return {"behavioral_embedding_distance": None if cosine is None else 1 - cosine}
