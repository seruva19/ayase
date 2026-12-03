"""Reference similarity of facial expression and head-pose correlations."""

from ._face_motion import FaceMotionModule, correlations, similarity


class MannerCorrelationsModule(FaceMotionModule):
    name = "manner_correlations"
    description = "Reference similarity of facial expression and head-pose correlations"
    implementation_status = "approximate"
    implementation_notes = "Compares upper triangles of MediaPipe blendshape and head-pose Pearson matrices by cosine similarity in place of OpenFace action units and a trained one-class classifier."
    implementation_review = "Validated on decoded video in Colab with pretrained parameters."
    provenance = "adapted"
    deviations = {"*": implementation_notes}
    sources = {
        "manner_correlation": "manner correlations, Agarwal, Farid et al., CVPRW 2019 (https://openaccess.thecvf.com/content_CVPRW_2019/html/Media_Forensics/Agarwal_Protecting_World_Leaders_Against_Deep_Fakes_CVPRW_2019_paper.html)",
    }
    metric_info = {"manner_correlation": "Reference similarity of facial expression and head-pose correlations (higher is closer)."}
    metric_groups = {"manner_correlation": "face"}

    def compare(self, left, right):
        return {"manner_correlation": similarity(correlations(left[1]), correlations(right[1]))}
