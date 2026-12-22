#include <iostream>
#include <cstdlib>
#include <ctime>
#include <termios.h>
#include <unistd.h>
#include <iomanip>
#include <cstdint>

using namespace std;

typedef uint64_t board_t;

class Game2048 {
private:
    board_t board;
    int score;
    struct termios orig_termios;

    static uint16_t row_left_table[65536];
    static uint16_t row_score_table[65536];
    static bool tables_initialized;

    void disableRawMode() {
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &orig_termios);
    }

    void enableRawMode() {
        tcgetattr(STDIN_FILENO, &orig_termios);
        struct termios raw = orig_termios;
        raw.c_lflag &= ~(ECHO | ICANON);
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw);
    }

    inline int getTile(board_t b, int row, int col) const {
        return (b >> ((row * 4 + col) * 4)) & 0xF;
    }

    inline void setTile(board_t& b, int row, int col, int val) const {
        int shift = (row * 4 + col) * 4;
        b = (b & ~(0xFULL << shift)) | ((uint64_t)val << shift);
    }

    inline int tileValue(int exp) const {
        return exp == 0 ? 0 : (1 << exp);
    }

    string getColor(int value) {
        switch(value) {
            case 0: return "\033[48;5;237m";
            case 2: return "\033[48;5;230m";
            case 4: return "\033[48;5;223m";
            case 8: return "\033[48;5;216m";
            case 16: return "\033[48;5;209m";
            case 32: return "\033[48;5;203m";
            case 64: return "\033[48;5;197m";
            case 128: return "\033[48;5;228m";
            case 256: return "\033[48;5;227m";
            case 512: return "\033[48;5;226m";
            case 1024: return "\033[48;5;220m";
            case 2048: return "\033[48;5;214m";
            default: return "\033[48;5;93m";
        }
    }

    string getTextColor(int value) {
        if (value <= 4 || value >= 7) return "\033[38;5;240m";
        return "\033[38;5;255m";
    }

    static void initTables() {
        if (tables_initialized) return;

        for (int row = 0; row < 65536; row++) {
            int tiles[4] = {
                (row >> 0) & 0xF,
                (row >> 4) & 0xF,
                (row >> 8) & 0xF,
                (row >> 12) & 0xF
            };

            int result[4] = {0, 0, 0, 0};
            int score = 0;
            int pos = 0;

            for (int i = 0; i < 4; i++) {
                if (tiles[i] != 0) {
                    result[pos++] = tiles[i];
                }
            }

            for (int i = 0; i < 3; i++) {
                if (result[i] != 0 && result[i] == result[i + 1]) {
                    result[i]++;
                    score += (1 << result[i]);
                    result[i + 1] = 0;
                }
            }

            int final[4] = {0, 0, 0, 0};
            pos = 0;
            for (int i = 0; i < 4; i++) {
                if (result[i] != 0) {
                    final[pos++] = result[i];
                }
            }

            row_left_table[row] = (final[0] << 0) | (final[1] << 4) | (final[2] << 8) | (final[3] << 12);
            row_score_table[row] = score;
        }

        tables_initialized = true;
    }

    inline uint16_t getRow(board_t b, int row) const {
        return (b >> (row * 16)) & 0xFFFF;
    }

    board_t moveLeft(board_t b, int& delta_score) const {
        board_t result = 0;
        delta_score = 0;

        for (int row = 0; row < 4; row++) {
            uint16_t r = getRow(b, row);
            result |= (uint64_t)row_left_table[r] << (row * 16);
            delta_score += row_score_table[r];
        }

        return result;
    }

    board_t moveRight(board_t b, int& delta_score) const {
        board_t result = 0;
        delta_score = 0;

        for (int row = 0; row < 4; row++) {
            uint16_t r = getRow(b, row);
            uint16_t reversed = ((r & 0xF) << 12) | ((r & 0xF0) << 4) |
                               ((r & 0xF00) >> 4) | ((r & 0xF000) >> 12);

            uint16_t moved = row_left_table[reversed];

            uint16_t final = ((moved & 0xF) << 12) | ((moved & 0xF0) << 4) |
                            ((moved & 0xF00) >> 4) | ((moved & 0xF000) >> 12);

            result |= (uint64_t)final << (row * 16);
            delta_score += row_score_table[reversed];
        }

        return result;
    }

    board_t transpose(board_t b) const {
        board_t a1 = b & 0xF0F00F0FF0F00F0FULL;
        board_t a2 = b & 0x0000F0F00000F0F0ULL;
        board_t a3 = b & 0x0F0F00000F0F0000ULL;
        board_t a = a1 | (a2 << 12) | (a3 >> 12);
        board_t b1 = a & 0xFF00FF0000FF00FFULL;
        board_t b2 = a & 0x00FF00FF00000000ULL;
        board_t b3 = a & 0x00000000FF00FF00ULL;
        return b1 | (b2 >> 24) | (b3 << 24);
    }

    board_t moveUp(board_t b, int& delta_score) const {
        b = transpose(b);
        b = moveLeft(b, delta_score);
        b = transpose(b);
        return b;
    }

    board_t moveDown(board_t b, int& delta_score) const {
        b = transpose(b);
        b = moveRight(b, delta_score);
        b = transpose(b);
        return b;
    }

    void addRandomTile() {
        int empty[16];
        int count = 0;

        board_t temp = board;
        for (int i = 0; i < 16; i++) {
            if ((temp & 0xF) == 0) {
                empty[count++] = i;
            }
            temp >>= 4;
        }

        if (count > 0) {
            int idx = rand() % count;
            int pos = empty[idx];
            int row = pos / 4;
            int col = pos % 4;
            int val = (rand() % 10 == 0) ? 2 : 1;
            setTile(board, row, col, val);
        }
    }

    bool canMove() const {
        board_t temp = board;
        for (int i = 0; i < 16; i++) {
            if ((temp & 0xF) == 0) return true;
            temp >>= 4;
        }

        for (int row = 0; row < 4; row++) {
            uint16_t r = getRow(board, row);
            for (int i = 0; i < 3; i++) {
                int t1 = (r >> (i * 4)) & 0xF;
                int t2 = (r >> ((i + 1) * 4)) & 0xF;
                if (t1 != 0 && t1 == t2) return true;
            }
        }

        board_t transposed = transpose(board);
        for (int row = 0; row < 4; row++) {
            uint16_t r = getRow(transposed, row);
            for (int i = 0; i < 3; i++) {
                int t1 = (r >> (i * 4)) & 0xF;
                int t2 = (r >> ((i + 1) * 4)) & 0xF;
                if (t1 != 0 && t1 == t2) return true;
            }
        }

        return false;
    }

    bool hasWon() const {
        board_t temp = board;
        for (int i = 0; i < 16; i++) {
            if ((temp & 0xF) == 11) return true;
            temp >>= 4;
        }
        return false;
    }

public:
    Game2048() : board(0), score(0) {
        initTables();
        srand(time(0));
        addRandomTile();
        addRandomTile();
    }

    void display() {
        system("clear");
        cout << "\n\033[1;36m  2048 GAME\033[0m\n";
        cout << "  Score: " << score << "\n\n";
        cout << "  Use Arrow Keys to move, Q to quit\n\n";

        for (int i = 0; i < 4; i++) {
            cout << "  ";
            for (int j = 0; j < 4; j++) {
                int exp = getTile(board, i, j);
                int val = tileValue(exp);
                string bg = getColor(val);
                string fg = getTextColor(val);

                cout << bg << fg;
                if (val == 0) {
                    cout << "      ";
                } else {
                    cout << setw(6) << val;
                }
                cout << "\033[0m";
            }
            cout << "\n  ";
            for (int j = 0; j < 4; j++) {
                int val = tileValue(getTile(board, i, j));
                cout << getColor(val) << "      \033[0m";
            }
            cout << "\n";
        }
        cout << "\n";
    }

    void play() {
        enableRawMode();

        while (true) {
            display();

            if (hasWon()) {
                cout << "  \033[1;32mYou won! Press Q to quit or continue playing.\033[0m\n";
            }

            if (!canMove()) {
                cout << "  \033[1;31mGame Over! No more moves.\033[0m\n";
                break;
            }

            char c;
            read(STDIN_FILENO, &c, 1);

            if (c == 'q' || c == 'Q') break;

            if (c == 27) {
                char seq[2];
                if (read(STDIN_FILENO, &seq[0], 1) != 1) continue;
                if (read(STDIN_FILENO, &seq[1], 1) != 1) continue;

                if (seq[0] == '[') {
                    board_t new_board;
                    int delta = 0;

                    switch (seq[1]) {
                        case 'A':
                            new_board = moveUp(board, delta);
                            break;
                        case 'B':
                            new_board = moveDown(board, delta);
                            break;
                        case 'C':
                            new_board = moveRight(board, delta);
                            break;
                        case 'D':
                            new_board = moveLeft(board, delta);
                            break;
                        default:
                            continue;
                    }

                    if (new_board != board) {
                        board = new_board;
                        score += delta;
                        addRandomTile();
                    }
                }
            }
        }

        disableRawMode();
        cout << "  Final Score: " << score << "\n\n";
    }
};

uint16_t Game2048::row_left_table[65536];
uint16_t Game2048::row_score_table[65536];
bool Game2048::tables_initialized = false;

int main() {
    Game2048 game;
    game.play();
    return 0;
}
