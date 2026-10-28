"""Portable data-path arguments shared by the training entry points."""

DATA_PATH_FIELDS = (
    'fc_root', 'timecourse_root', 'csv_path', 'view2_cache_dir',
    'scaffold1_root', 'scaffold2_root', 'triangles_root',
)
DATA_INT_FIELDS = ('scaffold_topk', 'triangle_flag', 'triangle_topk')


def add_data_arguments(parser, config_class):
    for name in DATA_PATH_FIELDS:
        parser.add_argument('--' + name, default=getattr(config_class, name))
    for name in DATA_INT_FIELDS:
        parser.add_argument('--' + name, type=int, default=getattr(config_class, name))


def data_kwargs(args):
    return {name: getattr(args, name) for name in DATA_PATH_FIELDS + DATA_INT_FIELDS}
