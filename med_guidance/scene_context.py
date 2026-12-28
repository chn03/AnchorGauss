"""Known scan region is a context hint, never a source of tissue labels."""
SCENE_CONTEXT_VERSION = 1

SCENE_CONTEXTS = {
    'head': (
        'head (cranial)',
        'This is a HEAD / CRANIAL CT reconstruction. Interpret visible skull bone and '
        'nonosseous intracranial or scalp tissue in this context. Do not assume every '
        'bright structure is bone or every dark region is soft tissue.'),
    'abdomen': (
        'abdomen',
        'This is an ABDOMEN CT reconstruction. Interpret visible abdominal soft tissue '
        'and abdominal wall tissue in this context; vertebral, rib or pelvic bone may '
        'be present only where actually visible. Do not assume a specific organ or bone '
        'must appear in every slice.'),
    'jaw': (
        'jaw (maxillofacial)',
        'This is a JAW / MAXILLOFACIAL CT reconstruction. Interpret visible mandibular '
        'or maxillary bone and surrounding nonosseous tissue in this context. Teeth '
        'and dental metal are not osseous bone. In the two-tissue task, a tooth-dominated '
        'or metal-dominated target that does not fit bone or soft tissue is unknown.'),
    'foot': (
        'foot',
        'This is a FOOT CT reconstruction. Interpret visible foot bone and surrounding '
        'skin, subcutaneous and other nonosseous tissue in this context. Adjacent ankle '
        'anatomy may be included only if visible. A target mixing bone, soft tissue and '
        'air without a clear tissue identity is uncertain.'),
    'chest': (
        'chest (thoracic)',
        'This is a CHEST / THORACIC CT reconstruction. Interpret visible rib, sternal '
        'or thoracic vertebral bone and nonosseous thoracic tissue in this context. '
        'Dark lung regions are not automatically outside-body background; distinguish '
        'visible tissue from air-only regions using structure and neighboring slices.'),
}


def region_name(case_name):
    return SCENE_CONTEXTS.get(str(case_name or '').strip().casefold(),
                              ('unspecified anatomical', ''))[0]


def scene_context(case_name):
    scene = str(case_name or '').strip().casefold()
    if scene in SCENE_CONTEXTS:
        specific = SCENE_CONTEXTS[scene][1]
    else:
        specific = 'No verified anatomical region metadata was supplied. Do not invent a scan region.'
    return (specific + '\nThe region is dataset context, not proof that a particular structure '
        'is present. Use visible image evidence; do not force labels to match this context. '
        'In tissue classification, ambiguous or inconsistent evidence must remain unknown.')
