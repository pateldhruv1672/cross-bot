import numpy as np
from crossbot.datagen.perception_survey import optical_look_at

def test_camera_target_projects_to_optical_centre():
    p = np.array([-.6,-.05,1.1])
    for d in (.22,.35,.5):
        T=optical_look_at(p,[1,0,.12],d)
        local=np.linalg.inv(T)@np.r_[p,1]
        assert np.allclose(local,[0,0,d,1])
        assert np.isclose(np.linalg.det(T[:3,:3]),1)
