import asyncio
import json
from unittest.mock import AsyncMock
from unittest.mock import patch
from datetime import datetime
from datetime import timezone
from uuid import UUID
from uuid import uuid4

import pytest

from core.constants.environments import TrainingStartPoint
from core.models.dataset_models import InstructTextDatasetType
from core.models.quant_models import QuantPenaltyUnit
from core.models.task_models import TaskType
from validator.endpoints import tournament_analytics
from validator.endpoints.tournament_analytics import get_tournament_details
from validator.scoring.constants import EMISSION_BURN_HOTKEY
from subnet_api.models import TournamentDetailsPublicResponse
from validator.tasks.models import InstructTextRawTask
from validator.tasks.models import QuantFreeformRawTask
from validator.tournament import round_results
from validator.tournament.crown import HeadToHead
from validator.tournament.crown import HeadToHeadOutcome
from validator.tournament.constants import CONTINUOUS_SFT_CHUNK_SCHEME
from validator.tournament.constants import TEXT_ROUND_THREE_TASK_TOP
from validator.tournament.models import BossComparison
from validator.tournament.models import BossHeadToHeadRecord
from validator.tournament.models import BossRankComparison
from validator.tournament.models import ClassificationTaskInfo
from validator.tournament.models import ContinuousSftTaskChunk
from validator.tournament.models import RoundStatus
from validator.tournament.models import RoundType
from validator.tournament.models import SeedRole
from validator.tournament.models import TournamentData
from validator.tournament.models import TournamentGroupData
from validator.tournament.models import TournamentPairData
from validator.tournament.models import TournamentParticipant
from validator.tournament.models import TournamentRoundData
from validator.tournament.models import TournamentScore
from validator.tournament.models import TournamentSeedTask
from validator.tournament.models import TournamentStatus
from validator.tournament.models import TournamentTask
from validator.tournament.models import TournamentType
from validator.tournament.models import TournamentTypeResult


# Mock data
MOCK_TOURNAMENT_ID = "tourn_abc123_20241201"
MOCK_GROUP_TASK_ID = str(uuid4())
MOCK_FINAL_TASK_ID = str(uuid4())

MOCK_TOURNAMENT = TournamentData(
    tournament_id=MOCK_TOURNAMENT_ID,
    tournament_type=TournamentType.TEXT,
    status=TournamentStatus.COMPLETED,
    base_winner_hotkey="5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",  # Previous winner
    winner_hotkey="5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"   # New winner who beat prev by 5%
)

MOCK_PARTICIPANTS = [
    TournamentParticipant(
        tournament_id=MOCK_TOURNAMENT_ID,
        hotkey="5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",  # Previous winner
        eliminated_in_round_id=None,
        final_position=2,
        training_repo="rayonlabs/previous-winner-model",
        training_commit_hash="abc123"
    ),
    TournamentParticipant(
        tournament_id=MOCK_TOURNAMENT_ID,
        hotkey="5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty",  # New winner
        eliminated_in_round_id=None,
        final_position=1,
        training_repo="rayonlabs/new-winner-model",
        training_commit_hash="def456"
    ),
    TournamentParticipant(
        tournament_id=MOCK_TOURNAMENT_ID,
        hotkey="5Fqe2VKtJpnm4MkHPNE8XWRwJhFTr3xQ3J2nZ6uHLpk9TqKm",  # Eliminated in groups
        eliminated_in_round_id=f"{MOCK_TOURNAMENT_ID}_round_001",
        final_position=3,
        training_repo="rayonlabs/eliminated-model",
        training_commit_hash="ghi789"
    ),
    TournamentParticipant(
        tournament_id=MOCK_TOURNAMENT_ID,
        hotkey="5D5aAkKjHbTq3J9pN2mQ7xR8sT6uV4wX3yZ1aBcDeF2gHiJk",  # Also eliminated in groups
        eliminated_in_round_id=f"{MOCK_TOURNAMENT_ID}_round_001",
        final_position=4,
        training_repo="rayonlabs/another-eliminated-model",
        training_commit_hash="jkl012"
    )
]

MOCK_ROUNDS = [
    TournamentRoundData(
        round_id=f"{MOCK_TOURNAMENT_ID}_round_001",
        tournament_id=MOCK_TOURNAMENT_ID,
        round_number=1,
        round_type=RoundType.GROUP,
        is_final_round=False,
        status=RoundStatus.COMPLETED
    ),
    TournamentRoundData(
        round_id=f"{MOCK_TOURNAMENT_ID}_round_002",
        tournament_id=MOCK_TOURNAMENT_ID,
        round_number=2,
        round_type=RoundType.KNOCKOUT,
        is_final_round=True,
        status=RoundStatus.COMPLETED
    )
]

MOCK_TASKS = [
    TournamentTask(
        tournament_id=MOCK_TOURNAMENT_ID,
        round_id=f"{MOCK_TOURNAMENT_ID}_round_001",
        task_id=MOCK_GROUP_TASK_ID,
        group_id=f"{MOCK_TOURNAMENT_ID}_round_001_group_001",
        pair_id=None
    ),
    TournamentTask(
        tournament_id=MOCK_TOURNAMENT_ID,
        round_id=f"{MOCK_TOURNAMENT_ID}_round_002",
        task_id=MOCK_FINAL_TASK_ID,
        group_id=None,
        pair_id=f"{MOCK_TOURNAMENT_ID}_round_002_pair_001"
    )
]

MOCK_GROUPS = [
    TournamentGroupData(
        group_id=f"{MOCK_TOURNAMENT_ID}_round_001_group_001",
        round_id=f"{MOCK_TOURNAMENT_ID}_round_001"
    )
]

MOCK_PAIRS = [
    TournamentPairData(
        pair_id=f"{MOCK_TOURNAMENT_ID}_round_002_pair_001",
        round_id=f"{MOCK_TOURNAMENT_ID}_round_002",
        hotkey1="5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",  # Previous winner
        hotkey2="5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty",  # New winner
        winner_hotkey="5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"  # New winner won
    )
]

# Group round scores - all 4 participants, top 2 advance
MOCK_GROUP_PARTICIPANT_SCORES = [
    {
        "hotkey": "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",  # Previous winner advances
        "quality_score": 1.0,
        "test_loss": 0.2000,
        "synth_loss": 0.2100,
        "score_reason": "Ranked 1st by test_loss_only"
    },
    {
        "hotkey": "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty",  # New winner advances
        "quality_score": 1.0,
        "test_loss": 0.2050,
        "synth_loss": 0.2150,
        "score_reason": "Ranked 2nd by test_loss_only"
    },
    {
        "hotkey": "5Fqe2VKtJpnm4MkHPNE8XWRwJhFTr3xQ3J2nZ6uHLpk9TqKm",  # Eliminated
        "quality_score": 0.0,
        "test_loss": 0.3000,
        "synth_loss": 0.3100,
        "score_reason": "Ranked below top 2 by test_loss_only"
    },
    {
        "hotkey": "5D5aAkKjHbTq3J9pN2mQ7xR8sT6uV4wX3yZ1aBcDeF2gHiJk",  # Eliminated
        "quality_score": 0.0,
        "test_loss": 0.3500,
        "synth_loss": 0.3600,
        "score_reason": "Ranked below top 2 by test_loss_only"
    }
]

# Final round scores - NEW WINNER BEATS PREVIOUS WINNER BY MORE THAN 5%
# Previous winner loss: 0.2000, New winner needs < 0.1905 to win (5% better)
# New winner loss: 0.1800 (10% better than 0.2000, so wins!)
MOCK_FINAL_PARTICIPANT_SCORES = [
    {
        "hotkey": "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty",  # New winner - 10% better!
        "quality_score": 1.0,
        "test_loss": 0.1800,  # 10% better than previous winner's 0.2000
        "synth_loss": 0.1850,
        "score_reason": "Ranked 1st by test_loss_only - beat previous winner by required 5%"
    },
    {
        "hotkey": "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",  # Previous winner
        "quality_score": 0.0,
        "test_loss": 0.2000,
        "synth_loss": 0.2100,
        "score_reason": "Ranked 2nd by test_loss_only - lost to contender who beat by >5%"
    }
]

MOCK_TASK_WINNERS = {
    MOCK_GROUP_TASK_ID: "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",  # Previous winner won group
    MOCK_FINAL_TASK_ID: "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"   # New winner won final
}

MOCK_TASK_DETAILS = {
    MOCK_GROUP_TASK_ID: type('MockTask', (), {
        'task_id': MOCK_GROUP_TASK_ID,
        'task_type': TaskType.INSTRUCTTEXTTASK,
        'model_id': 'microsoft/DialoGPT-medium',
        'status': 'success'
    })(),
    MOCK_FINAL_TASK_ID: type('MockTask', (), {
        'task_id': MOCK_FINAL_TASK_ID,
        'task_type': TaskType.INSTRUCTTEXTTASK,
        'model_id': 'microsoft/DialoGPT-medium',
        'status': 'success'
    })()
}

MOCK_FINAL_SCORES = [
    TournamentScore(hotkey="5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty", score=100.0),  # New winner
    TournamentScore(hotkey="5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY", score=95.0),   # Previous winner
    TournamentScore(hotkey="5Fqe2VKtJpnm4MkHPNE8XWRwJhFTr3xQ3J2nZ6uHLpk9TqKm", score=10.0),   # Eliminated
    TournamentScore(hotkey="5D5aAkKjHbTq3J9pN2mQ7xR8sT6uV4wX3yZ1aBcDeF2gHiJk", score=5.0)    # Eliminated
]

MOCK_TOURNAMENT_TYPE_RESULT = TournamentTypeResult(
    scores=MOCK_FINAL_SCORES,
    prev_winner_hotkey="5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",
    prev_winner_won_final=False  # Previous winner LOST final round!
)


class MockConfig:
    def __init__(self):
        self.psql_db = AsyncMock()


def get_mock_participant_scores(task_id, psql_db):
    """Return appropriate scores based on task_id"""
    if task_id == MOCK_GROUP_TASK_ID:
        return MOCK_GROUP_PARTICIPANT_SCORES
    elif task_id == MOCK_FINAL_TASK_ID:
        return MOCK_FINAL_PARTICIPANT_SCORES
    return []


def get_mock_task_details(task_id, psql_db):
    """Return appropriate task details based on task_id"""
    return MOCK_TASK_DETAILS.get(task_id)


def get_mock_tasks_for_round(round_id, psql_db):
    """Return appropriate tasks for round"""
    return [task for task in MOCK_TASKS if task.round_id == round_id]


@pytest.fixture(autouse=True)
def fresh_boss_comparisons_cache():
    tournament_analytics._boss_comparisons_cache.clear()
    yield
    tournament_analytics._boss_comparisons_cache.clear()


@pytest.fixture
def mock_config():
    return MockConfig()


@pytest.fixture
def mock_tournament_sql():
    with patch('validator.endpoints.tournament_analytics.tournament_sql') as mock:
        mock.get_tournament = AsyncMock(return_value=MOCK_TOURNAMENT)
        mock.get_tournament_participants = AsyncMock(return_value=MOCK_PARTICIPANTS)
        mock.get_tournament_rounds = AsyncMock(return_value=MOCK_ROUNDS)
        mock.get_tournament_tasks = AsyncMock(side_effect=get_mock_tasks_for_round)
        mock.get_tournament_groups = AsyncMock(return_value=MOCK_GROUPS)
        mock.get_tournament_group_members = AsyncMock(return_value=[
            type('MockMember', (), {'hotkey': p.hotkey})() for p in MOCK_PARTICIPANTS
        ])
        mock.get_tournament_pairs = AsyncMock(return_value=MOCK_PAIRS)
        mock.get_all_scores_and_losses_for_task = AsyncMock(side_effect=get_mock_participant_scores)
        mock.get_task_winners = AsyncMock(return_value=MOCK_TASK_WINNERS)
        mock.get_latest_completed_tournament = AsyncMock(return_value=MOCK_TOURNAMENT)
        yield mock


@pytest.fixture
def mock_task_sql():
    with patch('validator.endpoints.tournament_analytics.task_sql') as mock:
        mock.get_task = AsyncMock(side_effect=get_mock_task_details)
        yield mock


@pytest.fixture
def mock_tournament_scoring():
    with patch('validator.endpoints.tournament_analytics.calculate_tournament_type_scores_from_data') as mock:
        mock.return_value = MOCK_TOURNAMENT_TYPE_RESULT
        yield mock


@pytest.fixture
def mock_constants():
    with patch('validator.endpoints.tournament_analytics.get_emission_base_weights') as mock:
        mock.return_value = (
            {
                TournamentType.TEXT: 1.0,
                TournamentType.IMAGE: 0.5,
                TournamentType.ENVIRONMENT: 0.25,
            },
            False,
        )
        yield mock


@pytest.mark.asyncio
async def test_tournament_with_group_and_final_rounds(mock_config, mock_tournament_sql, mock_task_sql, mock_tournament_scoring, mock_constants):
    """Test tournament with group stage and final knockout, including 5% rule"""
    result = await get_tournament_details(MOCK_TOURNAMENT_ID, mock_config)
    
    # Print the actual JSON response
    print("\n=== ACTUAL ENDPOINT JSON RESPONSE ===")
    print(json.dumps(result.model_dump(), indent=2))
    print("=== END JSON RESPONSE ===\n")
    
    # Basic tournament info
    assert result.tournament_id == MOCK_TOURNAMENT_ID
    assert result.tournament_type == TournamentType.TEXT
    assert result.status == TournamentStatus.COMPLETED
    assert result.base_winner_hotkey == "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"  # Previous winner
    assert result.winner_hotkey == "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"    # New winner
    
    # Participants
    assert len(result.participants) == 4
    
    # Rounds
    assert len(result.rounds) == 2
    
    # Group round (Round 1)
    group_round = result.rounds[0]
    assert group_round.round_number == 1
    assert group_round.round_type == "group"
    assert group_round.is_final_round == False
    assert group_round.status == "completed"
    assert len(group_round.participants) == 4  # All 4 participants in group
    assert len(group_round.tasks) == 1
    
    # Group task
    group_task = group_round.tasks[0]
    assert group_task.task_id == MOCK_GROUP_TASK_ID
    assert group_task.group_id is not None
    assert group_task.pair_id is None
    assert group_task.winner == "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"  # Previous winner won group
    assert group_task.task_type == TaskType.INSTRUCTTEXTTASK
    assert len(group_task.participant_scores) == 4  # All 4 participants scored
    
    # Final round (Round 2)
    final_round = result.rounds[1]
    assert final_round.round_number == 2
    assert final_round.round_type == "knockout"
    assert final_round.is_final_round == True
    assert final_round.status == "completed"
    assert len(final_round.participants) == 2  # Only 2 participants in final
    assert len(final_round.tasks) == 1
    
    # Final task - This is where the 5% rule applies!
    final_task = final_round.tasks[0]
    assert final_task.task_id == MOCK_FINAL_TASK_ID
    assert final_task.group_id is None
    assert final_task.pair_id is not None
    assert final_task.winner == "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"  # New winner beat previous by >5%
    assert final_task.task_type == TaskType.INSTRUCTTEXTTASK
    assert len(final_task.participant_scores) == 2  # Only 2 participants in final
    
    # Verify the 5% rule is reflected in the scores
    final_scores = final_task.participant_scores
    new_winner_score = next(s for s in final_scores if s['hotkey'] == "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty")
    prev_winner_score = next(s for s in final_scores if s['hotkey'] == "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY")
    
    # New winner should have significantly better loss (0.1800 vs 0.2000 = 10% better)
    assert new_winner_score['test_loss'] < prev_winner_score['test_loss']
    improvement = (prev_winner_score['test_loss'] - new_winner_score['test_loss']) / prev_winner_score['test_loss']
    assert improvement > 0.05  # More than 5% improvement
    assert new_winner_score['quality_score'] == 1.0
    assert prev_winner_score['quality_score'] == 0.0
    
    # Final scores should reflect the new winner
    assert len(result.final_scores) == 4
    assert result.final_scores[0].hotkey == "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"  # New winner first
    assert result.final_scores[0].score == 100.0
    
    # Tournament type result should show prev winner lost final
    assert result.text_tournament_weight == 1.0
    assert result.image_tournament_weight == 0.5


def test_five_percent_rule_scenario():
    """Test that our mock data properly demonstrates the 5% rule"""
    # Previous winner's loss: 0.2000
    # New winner's loss: 0.1800
    # Improvement: (0.2000 - 0.1800) / 0.2000 = 0.10 = 10%
    
    prev_winner_loss = 0.2000
    new_winner_loss = 0.1800
    improvement = (prev_winner_loss - new_winner_loss) / prev_winner_loss
    
    assert improvement > 0.05, f"New winner improvement {improvement:.2%} should be > 5%"
    assert abs(improvement - 0.10) < 0.001, f"Expected ~10% improvement, got {improvement:.2%}"
    
    # For the 5% rule, new winner needs loss < prev_winner_loss * 0.95
    required_loss = prev_winner_loss * 0.95  # 0.1900
    assert new_winner_loss < required_loss, f"New winner loss {new_winner_loss} should be < {required_loss}"
    
    print(f"✅ 5% Rule Test: New winner loss {new_winner_loss} beats required {required_loss} by {improvement:.2%}")


if __name__ == "__main__":
    print("Testing tournament analytics with 5% rule...")
    
    # Test the 5% rule scenario
    test_five_percent_rule_scenario()
    
    # Run a manual async test
    async def manual_test():
        print("\n=== Manual Tournament Test ===")
        config = MockConfig()
        
        with patch('validator.endpoints.tournament_analytics.tournament_sql') as mock_sql, \
             patch('validator.endpoints.tournament_analytics.task_sql') as mock_task_sql, \
             patch('validator.endpoints.tournament_analytics.calculate_tournament_type_scores_from_data') as mock_scoring, \
             patch('validator.endpoints.tournament_analytics.get_emission_base_weights') as mock_base_weights:
            
            # Setup mocks
            mock_sql.get_tournament = AsyncMock(return_value=MOCK_TOURNAMENT)
            mock_sql.get_tournament_participants = AsyncMock(return_value=MOCK_PARTICIPANTS)
            mock_sql.get_tournament_rounds = AsyncMock(return_value=MOCK_ROUNDS)
            mock_sql.get_tournament_tasks = AsyncMock(side_effect=get_mock_tasks_for_round)
            mock_sql.get_tournament_groups = AsyncMock(return_value=MOCK_GROUPS)
            mock_sql.get_tournament_group_members = AsyncMock(return_value=[
                type('MockMember', (), {'hotkey': p.hotkey})() for p in MOCK_PARTICIPANTS
            ])
            mock_sql.get_tournament_pairs = AsyncMock(return_value=MOCK_PAIRS)
            mock_sql.get_all_scores_and_losses_for_task = AsyncMock(side_effect=get_mock_participant_scores)
            mock_sql.get_task_winners = AsyncMock(return_value=MOCK_TASK_WINNERS)
            mock_sql.get_latest_completed_tournament = AsyncMock(return_value=MOCK_TOURNAMENT)
            
            mock_task_sql.get_task = AsyncMock(side_effect=get_mock_task_details)
            mock_scoring.return_value = MOCK_TOURNAMENT_TYPE_RESULT
            mock_base_weights.return_value = {
                TournamentType.TEXT: 1.0,
                TournamentType.IMAGE: 0.5,
                TournamentType.ENVIRONMENT: 0.25,
            }
            
            try:
                result = await get_tournament_details(MOCK_TOURNAMENT_ID, config)
                print(f"✅ Tournament Details Test Passed!")
                print(f"   Tournament ID: {result.tournament_id}")
                print(f"   Previous Winner: {result.base_winner_hotkey}")
                print(f"   New Winner: {result.winner_hotkey}")
                print(f"   Participants: {len(result.participants)}")
                print(f"   Rounds: {len(result.rounds)}")
                
                # Check group round
                group_round = result.rounds[0]
                print(f"   Group Round: {group_round.round_number}, {len(group_round.participants)} participants")
                print(f"   Group Winner: {group_round.tasks[0].winner}")
                
                # Check final round
                final_round = result.rounds[1]
                print(f"   Final Round: {final_round.round_number}, {len(final_round.participants)} participants")
                print(f"   Final Winner: {final_round.tasks[0].winner}")
                
                # Check 5% rule
                final_task = final_round.tasks[0]
                new_winner_score = next(s for s in final_task.participant_scores if s['hotkey'] == result.winner_hotkey)
                prev_winner_score = next(s for s in final_task.participant_scores if s['hotkey'] == result.base_winner_hotkey)
                improvement = (prev_winner_score['test_loss'] - new_winner_score['test_loss']) / prev_winner_score['test_loss']
                print(f"   5% Rule: New winner beat previous by {improvement:.2%} (required >5%)")
                
            except Exception as e:
                print(f"❌ Test Failed: {e}")
                import traceback
                traceback.print_exc()
    
    asyncio.run(manual_test())


@pytest.mark.asyncio
async def test_the_displayed_scores_use_the_stored_boss_rank_comparisons(
    mock_config, mock_tournament_sql, mock_task_sql, mock_tournament_scoring, mock_constants
):
    """The same comparisons the weight setter reads, so a share redirected to the boss's side shows as it is set."""
    comparison = BossRankComparison(hotkey="5Contender", final_position=2, share_to_boss=True)
    with patch(
        "validator.endpoints.tournament_analytics.stored_boss_rank_comparisons", AsyncMock(return_value=[comparison])
    ) as stored:
        await get_tournament_details(MOCK_TOURNAMENT_ID, mock_config)

    stored.assert_awaited_once_with(MOCK_TOURNAMENT_ID, mock_config.psql_db)
    results_with_winners = mock_tournament_scoring.call_args.args[1]
    assert results_with_winners.boss_rank_comparisons == [comparison]


@pytest.mark.asyncio
async def test_the_details_show_the_stored_boss_head_to_heads_and_the_place_shares_they_pay(
    mock_config, mock_tournament_sql, mock_task_sql, mock_tournament_scoring, mock_constants
):
    """The same head-to-heads the weight setter reads, with the share of the pool each paid place gets from them."""
    third = MOCK_PARTICIPANTS[2].hotkey
    records = [
        BossHeadToHeadRecord(hotkey=third, final_position=3, task_id=f"task-{number}", round_number=number, outcome=outcome)
        for number, outcome in enumerate(
            (HeadToHeadOutcome.WIN, HeadToHeadOutcome.WITHIN_SMALLER, HeadToHeadOutcome.WIN), start=1
        )
    ]
    with patch(
        "validator.endpoints.tournament_analytics.stored_boss_head_to_heads", AsyncMock(return_value=records)
    ) as stored:
        details = await get_tournament_details(MOCK_TOURNAMENT_ID, mock_config)

    stored.assert_awaited_once_with(MOCK_TOURNAMENT_ID, mock_config.psql_db)
    assert details.boss_head_to_heads == records
    assert [(place.position, place.hotkey, place.bonus_wins) for place in details.place_shares] == [
        (1, MOCK_TOURNAMENT.winner_hotkey, 0),
        (2, MOCK_TOURNAMENT.base_winner_hotkey, 0),
        (3, third, 2),
    ]
    assert [place.share for place in details.place_shares] == pytest.approx([0.80, 0.10, 0.10])


@pytest.mark.asyncio
async def test_the_details_show_the_affine_task_prize_of_a_miner_outside_the_paid_places(
    mock_config, mock_tournament_sql, mock_task_sql, mock_tournament_scoring, mock_constants
):
    """Under the place shares with the Affine task prize, 3rd is not a paid place; its prize shows as its own share."""
    mock_tournament_sql.get_tournament = AsyncMock(
        return_value=MOCK_TOURNAMENT.model_copy(update={"created_at": datetime(2026, 12, 28, tzinfo=timezone.utc)})
    )
    third = MOCK_PARTICIPANTS[2].hotkey
    records = [
        BossHeadToHeadRecord(
            hotkey=third,
            final_position=3,
            task_id="task-3",
            round_number=3,
            outcome=HeadToHeadOutcome.WIN,
            is_affine_task=True,
            affine_top_scorer=True,
        )
    ]
    with patch("validator.endpoints.tournament_analytics.stored_boss_head_to_heads", AsyncMock(return_value=records)):
        details = await get_tournament_details(MOCK_TOURNAMENT_ID, mock_config)

    assert details.boss_head_to_heads == records
    assert [(place.position, place.hotkey, place.affine_prizes) for place in details.place_shares] == [
        (1, MOCK_TOURNAMENT.winner_hotkey, 0),
        (2, MOCK_TOURNAMENT.base_winner_hotkey, 0),
        (3, third, 1),
    ]
    # A text tournament: 2nd keeps the 10% text base (PLACE_SHARES_TEXT), 3rd holds only its Affine task prize.
    assert [place.share for place in details.place_shares] == pytest.approx([0.80, 0.10, 0.10])


@pytest.mark.asyncio
async def test_boss_comparisons_are_left_out_where_the_round_plan_is_not_played(
    mock_config, mock_tournament_sql, mock_task_sql, mock_tournament_scoring, mock_constants
):
    with patch("validator.endpoints.tournament_analytics.plays_round_plan", AsyncMock(return_value=False)):
        details = await get_tournament_details(MOCK_TOURNAMENT_ID, mock_config)

    assert all(task.boss_comparisons is None for round_ in details.rounds for task in round_.tasks)


@pytest.mark.asyncio
async def test_boss_comparisons_report_the_crown_verdict_of_each_miner(
    mock_config, mock_tournament_sql, mock_task_sql, mock_tournament_scoring, mock_constants
):
    """Every scored miner of a finished round 1-3 gets the outcome the crown reads for it."""
    rounds = [r.model_copy(update={"round_number": 1, "status": RoundStatus.COMPLETED, "is_final_round": False}) for r in MOCK_ROUNDS[:1]]
    mock_tournament_sql.get_tournament_rounds = AsyncMock(return_value=rounds)
    mock_tournament_sql.get_tournament_tasks = AsyncMock(
        return_value=[TournamentTask(tournament_id=MOCK_TOURNAMENT_ID, round_id=rounds[0].round_id, task_id=MOCK_GROUP_TASK_ID)]
    )
    comparison = AsyncMock(return_value=[BossComparison(hotkey="5Fqe", outcome="within_larger")])
    with patch("validator.endpoints.tournament_analytics.plays_round_plan", AsyncMock(return_value=True)), patch(
        "validator.endpoints.tournament_analytics.round_task_boss_comparisons", comparison
    ):
        details = await get_tournament_details(MOCK_TOURNAMENT_ID, mock_config)

    assert details.rounds[0].tasks[0].boss_comparisons == [BossComparison(hotkey="5Fqe", outcome="within_larger")]
    comparison.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_failed_boss_comparison_does_not_fail_the_endpoint(
    mock_config, mock_tournament_sql, mock_task_sql, mock_tournament_scoring, mock_constants
):
    rounds = [r.model_copy(update={"round_number": 1, "status": RoundStatus.COMPLETED, "is_final_round": False}) for r in MOCK_ROUNDS[:1]]
    mock_tournament_sql.get_tournament_rounds = AsyncMock(return_value=rounds)
    mock_tournament_sql.get_tournament_tasks = AsyncMock(
        return_value=[TournamentTask(tournament_id=MOCK_TOURNAMENT_ID, round_id=rounds[0].round_id, task_id=MOCK_GROUP_TASK_ID)]
    )
    with patch("validator.endpoints.tournament_analytics.plays_round_plan", AsyncMock(side_effect=RuntimeError("db"))):
        details = await get_tournament_details(MOCK_TOURNAMENT_ID, mock_config)

    assert details.rounds[0].tasks[0].boss_comparisons is None


def _freeform_task(task_id: str, unit: QuantPenaltyUnit) -> QuantFreeformRawTask:
    return QuantFreeformRawTask(
        task_id=UUID(task_id),
        is_organic=False,
        status="success",
        model_id="org/base",
        ds="org/ds",
        account_id=uuid4(),
        hours_to_complete=2.0,
        created_at=datetime(2026, 12, 14),
        dataset_type=InstructTextDatasetType(field_instruction="i", field_output="o"),
        penalty_unit=unit,
    )


@pytest.mark.asyncio
async def test_each_freeform_task_carries_its_loss_rule_in_its_own_unit(
    mock_config, mock_tournament_sql, mock_task_sql, mock_tournament_scoring, mock_constants
):
    tasks = {
        MOCK_GROUP_TASK_ID: _freeform_task(MOCK_GROUP_TASK_ID, QuantPenaltyUnit.NATS),
        MOCK_FINAL_TASK_ID: _freeform_task(MOCK_FINAL_TASK_ID, QuantPenaltyUnit.RATIO),
    }
    mock_task_sql.get_task = AsyncMock(side_effect=lambda task_id, psql_db: tasks[task_id])

    details = await get_tournament_details(MOCK_TOURNAMENT_ID, mock_config)

    nats, ratio = details.rounds[0].tasks[0], details.rounds[1].tasks[0]
    assert nats.penalty_unit == QuantPenaltyUnit.NATS
    assert (nats.budget_nats, nats.cap_nats, nats.penalty_curvature_nats) == (0.04, 0.08, 2500.0)
    assert (nats.knee, nats.cap, nats.penalty_curvature) == (None, None, None)
    assert ratio.penalty_unit == QuantPenaltyUnit.RATIO
    assert (ratio.knee, ratio.cap, ratio.penalty_curvature) == (1.04, 1.08, 2500.0)
    assert (ratio.budget_nats, ratio.cap_nats, ratio.penalty_curvature_nats) == (None, None, None)
    dumped = details.model_dump(mode="json")["rounds"][0]["tasks"][0]
    assert dumped["penalty_unit"] == "nats" and dumped["budget_nats"] == 0.04


@pytest.mark.asyncio
async def test_a_task_that_is_not_freeform_carries_no_loss_rule(
    mock_config, mock_tournament_sql, mock_task_sql, mock_tournament_scoring, mock_constants
):
    details = await get_tournament_details(MOCK_TOURNAMENT_ID, mock_config)

    task = details.rounds[0].tasks[0]
    rule = (task.penalty_unit, task.knee, task.cap, task.penalty_curvature, task.budget_nats, task.cap_nats)
    assert rule == (None,) * 6 and task.penalty_curvature_nats is None


ROUND_THREE_ID = f"{MOCK_TOURNAMENT_ID}_round_003"


def _instruct_task(task_id: str, **fields) -> InstructTextRawTask:
    return InstructTextRawTask(
        task_id=UUID(task_id),
        is_organic=False,
        status="success",
        model_id="org/base",
        ds=fields.pop("ds", "org/ds"),
        account_id=uuid4(),
        hours_to_complete=2.0,
        created_at=datetime(2026, 12, 28),
        field_instruction="instruction",
        field_output="output",
        test_data="https://bucket.example/test.json?X-Amz-Signature=secret",
        **fields,
    )


def _classification_task(task_id: str) -> InstructTextRawTask:
    return _instruct_task(
        task_id, ds="classification:jev-qwen3-8b:opaque-label", training_start_point=TrainingStartPoint.CONTINUOUS_SFT
    )


async def _round_three_details(mock_config, mock_tournament_sql, mock_task_sql, round_three_task, chunks=None, seeded=True):
    """Details of a tournament whose round 1 played a seed and whose round 3 played round_three_task."""
    rounds = [
        MOCK_ROUNDS[0],
        MOCK_ROUNDS[0].model_copy(update={"round_id": ROUND_THREE_ID, "round_number": 3}),
    ]
    tasks = {
        MOCK_ROUNDS[0].round_id: [TournamentTask(tournament_id=MOCK_TOURNAMENT_ID, round_id=rounds[0].round_id, task_id=MOCK_GROUP_TASK_ID, group_id="g1")],
        ROUND_THREE_ID: [TournamentTask(tournament_id=MOCK_TOURNAMENT_ID, round_id=ROUND_THREE_ID, task_id=MOCK_FINAL_TASK_ID, group_id="g3")],
    }
    details_by_id = {MOCK_GROUP_TASK_ID: _instruct_task(MOCK_GROUP_TASK_ID), MOCK_FINAL_TASK_ID: round_three_task}
    mock_tournament_sql.get_tournament_rounds = AsyncMock(return_value=rounds)
    mock_tournament_sql.get_tournament_tasks = AsyncMock(side_effect=lambda round_id, psql_db: tasks[round_id])
    mock_task_sql.get_task = AsyncMock(side_effect=lambda task_id, psql_db: details_by_id[task_id])
    seeds = [TournamentSeedTask(tournament_id=MOCK_TOURNAMENT_ID, role=SeedRole.TEXT_R1, task_id=UUID(MOCK_GROUP_TASK_ID))]
    get_chunks = AsyncMock(return_value=chunks or {})
    with patch("validator.endpoints.tournament_analytics.plays_round_plan", AsyncMock(return_value=False)), patch(
        "validator.endpoints.tournament_analytics.seeds_sql.get_seed_task_history", AsyncMock(return_value=seeds if seeded else [])
    ), patch("validator.endpoints.tournament_analytics.continuous_sft_sql.get_continuous_sft_task_chunks", get_chunks):
        details = await get_tournament_details(MOCK_TOURNAMENT_ID, mock_config)
    return details, get_chunks


@pytest.mark.asyncio
async def test_round_three_classification_task_carries_its_kind_lineage_and_stored_chunk_index(
    mock_config, mock_tournament_sql, mock_task_sql, mock_tournament_scoring, mock_constants
):
    chunk = ContinuousSftTaskChunk(
        task_id=UUID(MOCK_FINAL_TASK_ID), lineage="jev-qwen3-8b", train_index=7, chunk_scheme=CONTINUOUS_SFT_CHUNK_SCHEME
    )
    details, get_chunks = await _round_three_details(
        mock_config, mock_tournament_sql, mock_task_sql, _classification_task(MOCK_FINAL_TASK_ID), {MOCK_FINAL_TASK_ID: chunk}
    )

    round_one, round_three = details.rounds
    assert (round_one.round_task_top, round_one.tasks[0].task_kind, round_one.tasks[0].classification) == (None, None, None)
    assert round_three.round_task_top == TEXT_ROUND_THREE_TASK_TOP
    task = round_three.tasks[0]
    assert task.task_kind == "classification"
    assert task.classification == ClassificationTaskInfo(lineage="jev-qwen3-8b", chunk_index=7, chunks_total=None)
    get_chunks.assert_awaited_once_with([MOCK_FINAL_TASK_ID], mock_config.psql_db)

    public = TournamentDetailsPublicResponse.model_validate(details.model_dump(mode="json"))
    public_task = public.rounds[1].tasks[0]
    assert public.rounds[1].round_task_top == TEXT_ROUND_THREE_TASK_TOP
    assert public_task.task_kind == "classification"
    assert public_task.classification.model_dump() == {"lineage": "jev-qwen3-8b", "chunk_index": 7, "chunks_total": None}
    dumped = json.dumps(public.model_dump(mode="json"))
    assert "opaque-label" not in dumped and "X-Amz-Signature" not in dumped


@pytest.mark.asyncio
async def test_round_three_fallback_instruct_task_is_marked_as_the_fallback(
    mock_config, mock_tournament_sql, mock_task_sql, mock_tournament_scoring, mock_constants
):
    details, get_chunks = await _round_three_details(
        mock_config, mock_tournament_sql, mock_task_sql, _instruct_task(MOCK_FINAL_TASK_ID)
    )

    task = details.rounds[1].tasks[0]
    assert (task.task_kind, task.classification) == ("classification_fallback", None)
    assert details.rounds[1].round_task_top == TEXT_ROUND_THREE_TASK_TOP
    get_chunks.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "round_three_task, seeded",
    [
        # An instruct task drawn for a failed seed role carves a calibration set; the fallback never does.
        (_instruct_task(MOCK_FINAL_TASK_ID, carve_calibration=True), True),
        # A GRPO round 3 (the Affine layout) is neither kind.
        (_instruct_task(MOCK_FINAL_TASK_ID).model_copy(update={"task_type": TaskType.GRPOTASK}), True),
        # An unseeded text tournament plays no round plan.
        (_instruct_task(MOCK_FINAL_TASK_ID), False),
    ],
)
async def test_other_round_three_tasks_carry_no_kind(
    mock_config, mock_tournament_sql, mock_task_sql, mock_tournament_scoring, mock_constants, round_three_task, seeded
):
    details, _ = await _round_three_details(
        mock_config, mock_tournament_sql, mock_task_sql, round_three_task, seeded=seeded
    )

    task = details.rounds[1].tasks[0]
    assert (task.task_kind, task.classification) == (None, None)
    assert details.rounds[1].round_task_top == (TEXT_ROUND_THREE_TASK_TOP if seeded else None)
