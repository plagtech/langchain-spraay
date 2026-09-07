"""Spraay on-chain batch payment tools for LangChain.

Direct smart contract interaction for batch-sending ETH and ERC-20
tokens on Base using the Spraay V2 contract. Requires web3.

Install with: pip install langchain-spraay[onchain]
"""

from __future__ import annotations

import json
import os
from typing import Any, List, Optional, Type

from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

# Spraay V2 contract on Base Mainnet
DEFAULT_CONTRACT_ADDRESS = "0x1646452F98E36A3c9Cfc3eDD8868221E207B5eEC"
DEFAULT_RPC_URL = "https://mainnet.base.org"
BASE_CHAIN_ID = 8453
PROTOCOL_FEE_BPS = 30  # fallback only; live value read from feeBps()
MAX_FEE_BPS = 500  # mirrors the contract's on-chain cap (5%)
# ETH sentinel for sprayEqual
ZERO_ADDRESS = "0x0000000000000000000000000000000000000000"

# SprayContract ABI (relevant functions only).
# Copied verbatim from the verified source of
# 0x1646452F98E36A3c9Cfc3eDD8868221E207B5eEC on Base (chain 8453), as
# published on Sourcify. Do not hand-edit; regenerate from the verified ABI.
SPRAAY_ABI = [
    {
        "name": "sprayETH",
        "type": "function",
        "inputs": [
            {
                "name": "recipients",
                "type": "tuple[]",
                "components": [
                    {
                        "name": "recipient",
                        "type": "address",
                        "internalType": "address payable"
                    },
                    {
                        "name": "amount",
                        "type": "uint256",
                        "internalType": "uint256"
                    }
                ],
                "internalType": "struct SprayContract.Recipient[]"
            }
        ],
        "outputs": [],
        "stateMutability": "payable"
    },
    {
        "name": "sprayToken",
        "type": "function",
        "inputs": [
            {
                "name": "token",
                "type": "address",
                "internalType": "address"
            },
            {
                "name": "recipients",
                "type": "tuple[]",
                "components": [
                    {
                        "name": "recipient",
                        "type": "address",
                        "internalType": "address payable"
                    },
                    {
                        "name": "amount",
                        "type": "uint256",
                        "internalType": "uint256"
                    }
                ],
                "internalType": "struct SprayContract.Recipient[]"
            }
        ],
        "outputs": [],
        "stateMutability": "nonpayable"
    },
    {
        "name": "sprayEqual",
        "type": "function",
        "inputs": [
            {
                "name": "token",
                "type": "address",
                "internalType": "address"
            },
            {
                "name": "recipients",
                "type": "address[]",
                "internalType": "address payable[]"
            },
            {
                "name": "amountPerRecipient",
                "type": "uint256",
                "internalType": "uint256"
            }
        ],
        "outputs": [],
        "stateMutability": "payable"
    },
    {
        "name": "feeBps",
        "type": "function",
        "inputs": [],
        "outputs": [
            {
                "name": "",
                "type": "uint256",
                "internalType": "uint256"
            }
        ],
        "stateMutability": "view"
    },
    {
        "name": "calculateTotalCost",
        "type": "function",
        "inputs": [
            {
                "name": "totalAmount",
                "type": "uint256",
                "internalType": "uint256"
            }
        ],
        "outputs": [
            {
                "name": "",
                "type": "uint256",
                "internalType": "uint256"
            }
        ],
        "stateMutability": "view"
    }
]

ERC20_APPROVE_ABI = json.loads(
    """[
    {
        "inputs": [
            {"internalType": "address", "name": "spender", "type": "address"},
            {"internalType": "uint256", "name": "amount", "type": "uint256"}
        ],
        "name": "approve",
        "outputs": [{"internalType": "bool", "name": "", "type": "bool"}],
        "stateMutability": "nonpayable",
        "type": "function"
    }
]"""
)


def _get_web3():
    """Lazily import and return web3 module."""
    try:
        from web3 import Web3
        return Web3
    except ImportError:
        raise ImportError(
            "web3 is required for on-chain Spraay tools. "
            "Install it with: pip install langchain-spraay[onchain]"
        )


def _get_fee_bps(contract) -> int:
    """Read the current protocol fee (bps) from the contract, with fallback.

    The fee is owner-adjustable on-chain (capped at MAX_FEE_BPS); reading it
    live keeps the required msg.value / allowance correct if it changes.
    """
    try:
        fee_bps = contract.functions.feeBps().call()
        if isinstance(fee_bps, int) and 0 <= fee_bps <= MAX_FEE_BPS:
            return fee_bps
    except Exception:
        pass
    return PROTOCOL_FEE_BPS


def _get_connection() -> tuple:
    """Get web3 connection and account from environment."""
    Web3 = _get_web3()
    rpc_url = os.environ.get("SPRAAY_RPC_URL", DEFAULT_RPC_URL)
    private_key = os.environ.get("SPRAAY_PRIVATE_KEY")
    if not private_key:
        raise ValueError(
            "SPRAAY_PRIVATE_KEY environment variable is required. "
            "Set it to the private key of the wallet that will send payments."
        )
    contract_address = os.environ.get(
        "SPRAAY_CONTRACT_ADDRESS", DEFAULT_CONTRACT_ADDRESS
    )

    w3 = Web3(Web3.HTTPProvider(rpc_url))
    account = w3.eth.account.from_key(private_key)
    contract = w3.eth.contract(
        address=Web3.to_checksum_address(contract_address),
        abi=SPRAAY_ABI,
    )
    return w3, account, contract


# --- Input schemas ---


class BatchSendETHInput(BaseModel):
    """Input for batch sending equal ETH amounts."""

    recipients: List[str] = Field(
        description="List of recipient wallet addresses (max 200)"
    )
    amount_per_recipient_eth: str = Field(
        description="Amount of ETH to send to each recipient (e.g. '0.01')"
    )


class BatchSendTokenInput(BaseModel):
    """Input for batch sending equal ERC-20 token amounts."""

    token_address: str = Field(description="ERC-20 token contract address")
    recipients: List[str] = Field(
        description="List of recipient wallet addresses (max 200)"
    )
    amount_per_recipient: str = Field(
        description="Amount of tokens per recipient in human-readable units (e.g. '100')"
    )
    token_decimals: int = Field(
        default=18, description="Token decimal places (default 18)"
    )


class BatchSendETHVariableInput(BaseModel):
    """Input for batch sending variable ETH amounts."""

    recipients: List[str] = Field(
        description="List of recipient wallet addresses (max 200)"
    )
    amounts_eth: List[str] = Field(
        description="List of ETH amounts for each recipient (e.g. ['0.01', '0.05'])"
    )


class BatchSendTokenVariableInput(BaseModel):
    """Input for batch sending variable ERC-20 token amounts."""

    token_address: str = Field(description="ERC-20 token contract address")
    recipients: List[str] = Field(
        description="List of recipient wallet addresses (max 200)"
    )
    amounts: List[str] = Field(
        description="List of token amounts for each recipient"
    )
    token_decimals: int = Field(
        default=18, description="Token decimal places (default 18)"
    )


# --- Tools ---


class SpraayBatchSendETH(BaseTool):  # type: ignore[override]
    """Batch send equal ETH to multiple recipients on Base.

    Uses the Spraay V2 smart contract to distribute equal ETH amounts
    to up to 200 recipients in a single transaction, saving ~80% on
    gas vs individual transfers. A 0.3% protocol fee applies.

    Setup:
        .. code-block:: bash

            pip install langchain-spraay[onchain]
            export SPRAAY_PRIVATE_KEY="your-private-key"

    Example:
        .. code-block:: python

            from langchain_spraay import SpraayBatchSendETH

            tool = SpraayBatchSendETH()
            result = tool.invoke({
                "recipients": ["0xAbc...", "0xDef..."],
                "amount_per_recipient_eth": "0.01"
            })
    """

    name: str = "spraay_batch_send_eth"
    description: str = (
        "Send equal amounts of ETH to multiple recipients on Base in a single "
        "transaction using Spraay. Supports up to 200 recipients with ~80% gas "
        "savings. Input: list of recipient addresses and ETH amount per recipient."
    )
    args_schema: Type[BaseModel] = BatchSendETHInput

    def _run(
        self,
        recipients: List[str],
        amount_per_recipient_eth: str,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        try:
            Web3 = _get_web3()
            w3, account, contract = _get_connection()

            if len(recipients) > 200:
                return "Error: Maximum 200 recipients per transaction."

            checksummed = [Web3.to_checksum_address(r) for r in recipients]
            amount_wei = w3.to_wei(amount_per_recipient_eth, "ether")
            total_wei = amount_wei * len(checksummed)
            fee = total_wei * _get_fee_bps(contract) // 10000
            total_value = total_wei + fee

            # sprayEqual with token=address(0) is the contract's
            # native-ETH equal path; msg.value covers total + fee.
            tx = contract.functions.sprayEqual(
                ZERO_ADDRESS, checksummed, amount_wei
            ).build_transaction(
                {
                    "from": account.address,
                    "value": total_value,
                    "nonce": w3.eth.get_transaction_count(account.address, "pending"),
                    "chainId": BASE_CHAIN_ID,
                }
            )

            signed = account.sign_transaction(tx)
            tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
            receipt = w3.eth.wait_for_transaction_receipt(tx_hash)

            return (
                f"Success! Sent {amount_per_recipient_eth} ETH to "
                f"{len(checksummed)} recipients. "
                f"Tx: https://basescan.org/tx/{receipt['transactionHash'].hex()}"
            )
        except Exception as e:
            return f"Error: {e!s}"


class SpraayBatchSendToken(BaseTool):  # type: ignore[override]
    """Batch send equal ERC-20 tokens to multiple recipients on Base.

    Uses the Spraay V2 contract. Automatically handles token approval.

    Setup:
        .. code-block:: bash

            pip install langchain-spraay[onchain]
            export SPRAAY_PRIVATE_KEY="your-private-key"

    Example:
        .. code-block:: python

            from langchain_spraay import SpraayBatchSendToken

            tool = SpraayBatchSendToken()
            result = tool.invoke({
                "token_address": "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913",
                "recipients": ["0xAbc...", "0xDef..."],
                "amount_per_recipient": "10",
                "token_decimals": 6
            })
    """

    name: str = "spraay_batch_send_token"
    description: str = (
        "Send equal amounts of an ERC-20 token to multiple recipients on Base "
        "in a single transaction using Spraay. Supports up to 200 recipients. "
        "Handles token approval automatically. Input: token address, recipients, "
        "amount per recipient, and token decimals."
    )
    args_schema: Type[BaseModel] = BatchSendTokenInput

    def _run(
        self,
        token_address: str,
        recipients: List[str],
        amount_per_recipient: str,
        token_decimals: int = 18,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        try:
            Web3 = _get_web3()
            w3, account, contract = _get_connection()

            if len(recipients) > 200:
                return "Error: Maximum 200 recipients per transaction."

            checksummed = [Web3.to_checksum_address(r) for r in recipients]
            token_addr = Web3.to_checksum_address(token_address)
            amount_raw = int(float(amount_per_recipient) * (10**token_decimals))
            total_amount = amount_raw * len(checksummed)
            fee_units = total_amount * _get_fee_bps(contract) // 10000
            # The contract pulls total + fee via transferFrom, so the
            # allowance must cover both.
            total_with_fee = total_amount + fee_units

            contract_address = os.environ.get(
                "SPRAAY_CONTRACT_ADDRESS", DEFAULT_CONTRACT_ADDRESS
            )

            # Approve tokens
            token_contract = w3.eth.contract(
                address=token_addr, abi=ERC20_APPROVE_ABI
            )
            approve_tx = token_contract.functions.approve(
                Web3.to_checksum_address(contract_address), total_with_fee
            ).build_transaction(
                {
                    "from": account.address,
                    "nonce": w3.eth.get_transaction_count(account.address, "pending"),
                    "chainId": BASE_CHAIN_ID,
                }
            )
            signed_approve = account.sign_transaction(approve_tx)
            approve_hash = w3.eth.send_raw_transaction(
                signed_approve.raw_transaction
            )
            w3.eth.wait_for_transaction_receipt(approve_hash)

            # Send batch
            tx = contract.functions.sprayEqual(
                token_addr, checksummed, amount_raw
            ).build_transaction(
                {
                    "from": account.address,
                    "nonce": w3.eth.get_transaction_count(account.address, "pending"),
                    "chainId": BASE_CHAIN_ID,
                }
            )
            signed = account.sign_transaction(tx)
            tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
            receipt = w3.eth.wait_for_transaction_receipt(tx_hash)

            return (
                f"Success! Sent {amount_per_recipient} tokens to "
                f"{len(checksummed)} recipients. "
                f"Tx: https://basescan.org/tx/{receipt['transactionHash'].hex()}"
            )
        except Exception as e:
            return f"Error: {e!s}"


class SpraayBatchSendETHVariable(BaseTool):  # type: ignore[override]
    """Batch send variable ETH amounts to multiple recipients on Base.

    Each recipient gets their specified amount. Useful for payroll,
    bounty distribution, or revenue sharing.

    Setup:
        .. code-block:: bash

            pip install langchain-spraay[onchain]
            export SPRAAY_PRIVATE_KEY="your-private-key"

    Example:
        .. code-block:: python

            from langchain_spraay import SpraayBatchSendETHVariable

            tool = SpraayBatchSendETHVariable()
            result = tool.invoke({
                "recipients": ["0xAbc...", "0xDef..."],
                "amounts_eth": ["0.01", "0.05"]
            })
    """

    name: str = "spraay_batch_send_eth_variable"
    description: str = (
        "Send different amounts of ETH to multiple recipients on Base in a "
        "single transaction using Spraay. Each recipient gets their specified "
        "amount. Supports up to 200 recipients. Input: list of recipient "
        "addresses and corresponding ETH amounts."
    )
    args_schema: Type[BaseModel] = BatchSendETHVariableInput

    def _run(
        self,
        recipients: List[str],
        amounts_eth: List[str],
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        try:
            Web3 = _get_web3()
            w3, account, contract = _get_connection()

            if len(recipients) != len(amounts_eth):
                return "Error: recipients and amounts_eth must have the same length."
            if len(recipients) > 200:
                return "Error: Maximum 200 recipients per transaction."

            checksummed = [Web3.to_checksum_address(r) for r in recipients]
            amounts_wei = [w3.to_wei(a, "ether") for a in amounts_eth]
            total_wei = sum(amounts_wei)
            fee = total_wei * _get_fee_bps(contract) // 10000
            total_value = total_wei + fee

            # sprayETH takes an array of Recipient structs: (address, amount).
            tx = contract.functions.sprayETH(
                list(zip(checksummed, amounts_wei))
            ).build_transaction(
                {
                    "from": account.address,
                    "value": total_value,
                    "nonce": w3.eth.get_transaction_count(account.address, "pending"),
                    "chainId": BASE_CHAIN_ID,
                }
            )

            signed = account.sign_transaction(tx)
            tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
            receipt = w3.eth.wait_for_transaction_receipt(tx_hash)

            total_eth = sum(float(a) for a in amounts_eth)
            return (
                f"Success! Sent {total_eth} ETH total to "
                f"{len(checksummed)} recipients (variable amounts). "
                f"Tx: https://basescan.org/tx/{receipt['transactionHash'].hex()}"
            )
        except Exception as e:
            return f"Error: {e!s}"


class SpraayBatchSendTokenVariable(BaseTool):  # type: ignore[override]
    """Batch send variable ERC-20 token amounts on Base.

    Each recipient gets their specified amount. Automatically handles
    token approval.

    Setup:
        .. code-block:: bash

            pip install langchain-spraay[onchain]
            export SPRAAY_PRIVATE_KEY="your-private-key"

    Example:
        .. code-block:: python

            from langchain_spraay import SpraayBatchSendTokenVariable

            tool = SpraayBatchSendTokenVariable()
            result = tool.invoke({
                "token_address": "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913",
                "recipients": ["0xAbc...", "0xDef..."],
                "amounts": ["100", "250"],
                "token_decimals": 6
            })
    """

    name: str = "spraay_batch_send_token_variable"
    description: str = (
        "Send different amounts of an ERC-20 token to multiple recipients on "
        "Base in a single transaction using Spraay. Each recipient gets their "
        "specified amount. Handles token approval automatically. Input: token "
        "address, recipients, corresponding amounts, and token decimals."
    )
    args_schema: Type[BaseModel] = BatchSendTokenVariableInput

    def _run(
        self,
        token_address: str,
        recipients: List[str],
        amounts: List[str],
        token_decimals: int = 18,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        try:
            Web3 = _get_web3()
            w3, account, contract = _get_connection()

            if len(recipients) != len(amounts):
                return "Error: recipients and amounts must have the same length."
            if len(recipients) > 200:
                return "Error: Maximum 200 recipients per transaction."

            checksummed = [Web3.to_checksum_address(r) for r in recipients]
            token_addr = Web3.to_checksum_address(token_address)
            amounts_raw = [
                int(float(a) * (10**token_decimals)) for a in amounts
            ]
            total_amount = sum(amounts_raw)
            fee_units = total_amount * _get_fee_bps(contract) // 10000
            # The contract pulls total + fee via transferFrom, so the
            # allowance must cover both.
            total_with_fee = total_amount + fee_units

            contract_address = os.environ.get(
                "SPRAAY_CONTRACT_ADDRESS", DEFAULT_CONTRACT_ADDRESS
            )

            # Approve tokens
            token_contract = w3.eth.contract(
                address=token_addr, abi=ERC20_APPROVE_ABI
            )
            approve_tx = token_contract.functions.approve(
                Web3.to_checksum_address(contract_address), total_with_fee
            ).build_transaction(
                {
                    "from": account.address,
                    "nonce": w3.eth.get_transaction_count(account.address, "pending"),
                    "chainId": BASE_CHAIN_ID,
                }
            )
            signed_approve = account.sign_transaction(approve_tx)
            approve_hash = w3.eth.send_raw_transaction(
                signed_approve.raw_transaction
            )
            w3.eth.wait_for_transaction_receipt(approve_hash)

            # Send batch
            tx = contract.functions.sprayToken(
                token_addr, list(zip(checksummed, amounts_raw))
            ).build_transaction(
                {
                    "from": account.address,
                    "nonce": w3.eth.get_transaction_count(account.address, "pending"),
                    "chainId": BASE_CHAIN_ID,
                }
            )
            signed = account.sign_transaction(tx)
            tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
            receipt = w3.eth.wait_for_transaction_receipt(tx_hash)

            total_tokens = sum(float(a) for a in amounts)
            return (
                f"Success! Sent {total_tokens} tokens total to "
                f"{len(checksummed)} recipients (variable amounts). "
                f"Tx: https://basescan.org/tx/{receipt['transactionHash'].hex()}"
            )
        except Exception as e:
            return f"Error: {e!s}"
