"""Seperate module containing default configruations for the data preprocessor to clean up main file"""

from .static import (
    CategoricalFeature,
    NumericFeature,
    NumericStringFeature,
    CategoricalPathFeature,
)
from .hybrid import (
    HybridCategoricalFeature,
    HybridGroupedCategoricalFeature,
    RiskScoreFeature,
)
from .apache import DynamicApacheScore


# Default configuration for columns to build the static table
# Structure: {
#   <table>: [
#       <column>: {
#           name: <name>,
#           dtype: <dtype>,
#           mappings: { <original>: <mapping> }
#       }
#   ]
# }
STATIC_COLUMNS = {
    "patient": {
        "gender": {"name": "gender", "dtype": "category"},
        "age": {"name": "age", "dtype": "float64", "mappings": {"> 89": "90"}},
        "admissionheight": {
            "name": "height",
            "dtype": "float64",
        },
        "admissionweight": {"name": "weight", "dtype": "float64"},
        "unitdischargestatus": {"name": "mortality", "dtype": "category"},
        "unitdischargelocation": {"name": "discharge", "dtype": "category"},
    },
    "pastHistory": {"pasthistorypath": {"name": "diagnosis", "dtype": "category"}},
}

# Default configuration for static variables
# Structure: {
#   <name>: {
#       class: <StaticFeature subclass name>,
#       **<kwargs required by default_config()>
#   }
# }
STATIC_VARIABLES = {
    "gender": {"class": CategoricalFeature.__name__},
    "age": {
        "class": NumericFeature.__name__,
    },
    "height": {
        "class": NumericFeature.__name__,
    },
    "weight": {
        "class": NumericFeature.__name__,
    },
    "diagnosis": {
        "class": CategoricalPathFeature.__name__,
        "drop": 4,
        "keep": 2,
    },
}


# Default configuration for label variables
# Structure: {
#   <name>: {
#       class: <HybridFeature subclass name>,
#       **<kwargs required by default_config()>
#   }
# }
LABEL_VARIABLES = {
    "mortality": {
        "class": HybridCategoricalFeature.__name__,
    },
    "discharge": {
        "class": HybridGroupedCategoricalFeature.__name__,
    },
    "apache": {
        "class": DynamicApacheScore.__name__,
    },
}
