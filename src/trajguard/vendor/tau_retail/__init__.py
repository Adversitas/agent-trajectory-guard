"""Retail tools vendored from sierra-research/tau-bench (MIT License, Copyright Sierra).

Only the import of the ``Tool`` base class was changed. See ``LICENSE`` in this folder.
"""

from trajguard.vendor.tau_retail.calculate import Calculate
from trajguard.vendor.tau_retail.cancel_pending_order import CancelPendingOrder
from trajguard.vendor.tau_retail.exchange_delivered_order_items import (
    ExchangeDeliveredOrderItems,
)
from trajguard.vendor.tau_retail.find_user_id_by_email import FindUserIdByEmail
from trajguard.vendor.tau_retail.find_user_id_by_name_zip import FindUserIdByNameZip
from trajguard.vendor.tau_retail.get_order_details import GetOrderDetails
from trajguard.vendor.tau_retail.get_product_details import GetProductDetails
from trajguard.vendor.tau_retail.get_user_details import GetUserDetails
from trajguard.vendor.tau_retail.list_all_product_types import ListAllProductTypes
from trajguard.vendor.tau_retail.modify_pending_order_address import (
    ModifyPendingOrderAddress,
)
from trajguard.vendor.tau_retail.modify_pending_order_items import (
    ModifyPendingOrderItems,
)
from trajguard.vendor.tau_retail.modify_pending_order_payment import (
    ModifyPendingOrderPayment,
)
from trajguard.vendor.tau_retail.modify_user_address import ModifyUserAddress
from trajguard.vendor.tau_retail.return_delivered_order_items import (
    ReturnDeliveredOrderItems,
)
from trajguard.vendor.tau_retail.think import Think
from trajguard.vendor.tau_retail.transfer_to_human_agents import TransferToHumanAgents

ALL_TOOLS = [
    Calculate,
    CancelPendingOrder,
    ExchangeDeliveredOrderItems,
    FindUserIdByEmail,
    FindUserIdByNameZip,
    GetOrderDetails,
    GetProductDetails,
    GetUserDetails,
    ListAllProductTypes,
    ModifyPendingOrderAddress,
    ModifyPendingOrderItems,
    ModifyPendingOrderPayment,
    ModifyUserAddress,
    ReturnDeliveredOrderItems,
    Think,
    TransferToHumanAgents,
]
