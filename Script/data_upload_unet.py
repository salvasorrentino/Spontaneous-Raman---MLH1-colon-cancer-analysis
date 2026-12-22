import os

SAMPLE_PATH = r"../Analysis_Code_And_Data/data"

samples = [

    {
        "patient_id": "m1251925A_1",
        "fov_id": "A",
        "raman": os.path.join(
            SAMPLE_PATH,
            "ihc_m1251925A_1_#3/ihc_m1251925A_1_sample#3_confocal_raman_img.pickle"
        ),
        "labels": os.path.join(
            SAMPLE_PATH,
            "ihc_m1251925A_1_#3/label_unet.pickle"
        )
    },

    {
        "patient_id": "m1260129A_6",
        "fov_id": "A",
        "raman": os.path.join(
            SAMPLE_PATH,
            "ihc_m1260129A_6_#4/ihc_m1260129a_6_sample_4_confocal_raman_img.pickle"
        ),
        "labels": os.path.join(
            SAMPLE_PATH,
            "ihc_m1260129A_6_#4/label_unet.pickle"
        )
    },

    {
        "patient_id": "m1260246A_1",
        "fov_id": "A",
        "raman": os.path.join(
            SAMPLE_PATH,
            "ihc_m1260246A_1_#1/ihc_m1260246A_1_sample#1_confocal_raman_img.pickle"
        ),
        "labels": os.path.join(
            SAMPLE_PATH,
            "ihc_m1260246A_1_#1/label_unet.pickle"
        )
    },

    {
        "patient_id": "ti_1_mad20-587",
        "fov_id": "A",
        "raman": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_1_mad20-587_#5/ihc_ti_1_mad20-587_sample_#5_confocal_raman_img.pickle"
        ),
        "labels": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_1_mad20-587_#5/label_unet.pickle"
        )
    },

    {
        "patient_id": "ti_1_mad20-808",
        "fov_id": "A",
        "raman": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_1_mad20-808_#2/ihc_ti_1_mad20-808_duodenum_sample_#2_confocal_raman_img.pickle"
        ),
        "labels": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_1_mad20-808_#2/label_unet.pickle"
        )
    },

    {
        "patient_id": "ti_1_mad21-87",
        "fov_id": "A",
        "raman": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_1_mad21-87_#1/ihc_ti_1_mad21-87_sample_#1_confocal_raman_img.pickle"
        ),
        "labels": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_1_mad21-87_#1/label_unet.pickle"
        )
    },

    {
        "patient_id": "ti_1_mad22-120",
        "fov_id": "A",
        "raman": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_1_mad22-120_#6/ti_1_mad22-120_#6_confocal_raman_img.pickle"
        ),
        "labels": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_1_mad22-120_#6/label_unet.pickle"
        )
    },

    {
        "patient_id": "ti_1_mad23-1091",
        "fov_id": "A",
        "raman": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_1_mad23-1091_#3/ti_1_mad23-1091_sample_#3_confocal_raman_img.pickle"
        ),
        "labels": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_1_mad23-1091_#3/label_unet.pickle"
        )
    },

    {
        "patient_id": "ti_1_mad23-1168",
        "fov_id": "A",
        "raman": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_1_mad23-1168_#11/ti_1_mad23-1168_sample_#11_confocal_raman_img.pickle"
        ),
        "labels": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_1_mad23-1168_#11/label_unet.pickle"
        )
    },

    {
        "patient_id": "ti_1_mad24-111",
        "fov_id": "A",
        "raman": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_1_mad24-111_#1/ti_1_mad24-111_sample_#1_confocal_raman_img.pickle"
        ),
        "labels": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_1_mad24-111_#1/label_unet.pickle"
        )
    },

    {
        "patient_id": "ti_1_mad220-781",
        "fov_id": "A",
        "raman": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_1_mad220-781_#1/ihc_ti_1_mad220-781_sample_#1_confocal_raman_img.pickle"
        ),
        "labels": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_1_mad220-781_#1/label_unet.pickle"
        )
    },

    {
        "patient_id": "ti_2_mad20-179",
        "fov_id": "A",
        "raman": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_2_mad20-179_#1/ihc_ti_2_mad20-179_sample_#1_confocal_raman_img.pickle"
        ),
        "labels": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_2_mad20-179_#1/label_unet.pickle"
        )
    },

    {
        "patient_id": "ti_3_mad023-632",
        "fov_id": "A",
        "raman": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_3_mad023-632_#2/ti_3_mad023-632_#2_confocal_raman_img.pickle"
        ),
        "labels": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_3_mad023-632_#2/label_unet.pickle"
        )
    },

    {
        "patient_id": "ti_4_mad20-179",
        "fov_id": "A",
        "raman": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_4_mad20-179_#1/ihc_ti_4_mad20-179_sample_#1_confocal_raman_img.pickle"
        ),
        "labels": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_4_mad20-179_#1/label_unet.pickle"
        )
    },

    # Patient with two FOVs

    {
        "patient_id": "ti_7_mad21-104",
        "fov_id": "A",
        "raman": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_7_mad21-104_#5_#10/ihc_ti_7_mad21-104_#5/ti_7_mad21-104_#5_confocal_raman_img.pickle"
        ),
        "labels": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_7_mad21-104_#5_#10/ihc_ti_7_mad21-104_#5/label_unet.pickle"
        )
    },

    {
        "patient_id": "ti_7_mad21-104",
        "fov_id": "B",
        "raman": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_7_mad21-104_#5_#10/ihc_ti_7_mad21-104_#10/ti_7_mad21-104_sample_#10_confocal_raman_img.pickle"
        ),
        "labels": os.path.join(
            SAMPLE_PATH,
            "ihc_ti_7_mad21-104_#5_#10/ihc_ti_7_mad21-104_#10/label_unet.pickle"
        )
    },
]