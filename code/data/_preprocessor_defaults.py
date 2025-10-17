"""Seperate module containing default configruations for the data preprocessor to clean up main file"""

from .static import CategoricalFeature, NumericFeature, NumericStringFeature
from .hybrid import DischargeFeature

# Default configuration for static variables
# Structure: {
#   <table>: {
#       name: <name>,
#       class: <StaticFeature subclass name>,
#       column: <column>,
#       **<kwargs required by default_config()>
#   }
# }
STATIC_VARIABLES = {
    "patient": [
        {"name": "gender", "class": CategoricalFeature.__name__, "column": "gender"},
        {
            "name": "age",
            "class": NumericStringFeature.__name__,
            "column": "age",
            "mappings": {"> 89": "90"},
        },
        {
            "name": "height",
            "class": NumericFeature.__name__,
            "column": "admissionheight",
        },
    ]
}


# Default configuration for label variables
# Structure: {
#   <table>: {
#       name: <name>,
#       class: <HybridFeature subclass name>,
#       column: <column>,
#       **<kwargs required by default_config()>
#   }
# }
LABEL_VARIABLES = {
    "patient": [
        {
            "name": "mortality",
            "class": DischargeFeature.__name__,
            "column": "unitdischargestatus",
        }
    ]
}
