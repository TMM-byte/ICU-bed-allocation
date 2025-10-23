# Project Directory Overview

This workspace contains two distinct projects:

---

## 1. E-Learning App (Lightweight Prototype)

**Location**: Root directory (`/tmp/cc-agent/58548714/project/`)

**Description**: A lightweight e-learning application built with vanilla HTML, CSS, and JavaScript.

**Features**:
- Browse course catalog (3+ courses)
- View course details
- Mark courses as completed
- User authentication (login/sign-up)
- Progress tracking via Supabase database

**Tech Stack**:
- HTML5, CSS3, JavaScript (ES6+)
- Supabase (database + authentication)
- Vite (build tool)

**Quick Start**:
```bash
npm install
npm run dev  # Development server
npm run build  # Production build
```

**Files**:
- `index.html` - Main HTML structure
- `styles.css` - Complete styling
- `main.js` - Application logic
- `auth.js` - Authentication handling
- `courses.js` - Course management
- `supabase.js` - Supabase client

---

## 2. Healthcare ICU Allocation System (ML Project)

**Location**: `healthcare-rl/` directory

**Description**: An advanced Reinforcement Learning system for optimizing ICU bed allocation, supporting UN SDG 3: Good Health and Well-being.

**Features**:
- Custom OpenAI Gym environment
- PPO/DQN reinforcement learning agents
- Synthetic healthcare dataset generation
- Fairness monitoring and bias detection
- Interactive Streamlit web interface
- Comprehensive ethical guidelines
- Training and evaluation framework
- Performance visualization tools

**Tech Stack**:
- Python 3.8+
- OpenAI Gym, Stable-Baselines3, PyTorch
- Streamlit, Plotly, Matplotlib
- NumPy, Pandas, Scikit-learn

**Quick Start**:
```bash
cd healthcare-rl/
pip install -r requirements.txt

# Option 1: Web interface (fastest)
streamlit run app.py

# Option 2: Train model
python train.py --total-timesteps 50000
```

**Key Files**:
- `train.py` - Main training script
- `app.py` - Streamlit web interface
- `data/dataset_generator.py` - Data generation
- `environments/icu_env.py` - Gym environment
- `agents/rl_agent.py` - RL algorithms
- `README.md` - Full documentation
- `QUICKSTART.md` - 5-minute guide
- `ETHICS.md` - Ethical considerations

**Documentation**:
- See `healthcare-rl/README.md` for complete documentation
- See `healthcare-rl/QUICKSTART.md` for quick start
- See `healthcare-rl/ETHICS.md` for ethical guidelines
- See `healthcare-rl/PROJECT_SUMMARY.md` for overview

---

## Project Comparison

| Aspect | E-Learning App | Healthcare RL System |
|--------|----------------|----------------------|
| **Purpose** | Course management | Healthcare optimization |
| **Complexity** | Lightweight prototype | Advanced ML system |
| **Tech Level** | Beginner-friendly | Advanced ML/AI |
| **Stack** | HTML/CSS/JS | Python ML libraries |
| **Database** | Supabase | Supabase (optional) |
| **Lines of Code** | ~800 | ~1500+ |
| **Setup Time** | 2 minutes | 5-15 minutes |
| **Use Case** | Educational platform | Medical decision support |

---

## Which Project to Explore?

### Choose E-Learning App if you want:
- Simple, clean web development
- Vanilla JavaScript practice
- Database integration basics
- User authentication
- Rapid prototyping

### Choose Healthcare RL if you want:
- Machine learning / AI
- Reinforcement learning
- Healthcare applications
- Ethical AI considerations
- Complex system design
- SDG impact demonstration

---

## Getting Started

### E-Learning App:
```bash
# In project root
npm install
npm run dev
# Open http://localhost:5173
```

### Healthcare RL System:
```bash
# Navigate to healthcare-rl
cd healthcare-rl/

# Install and run
pip install -r requirements.txt
streamlit run app.py
# Opens in browser automatically
```

---

## System Requirements

### E-Learning App:
- Node.js 16+
- npm or yarn
- Modern web browser
- 100MB disk space

### Healthcare RL System:
- Python 3.8+
- pip package manager
- 4GB RAM minimum
- 500MB disk space
- Modern web browser (for Streamlit)
- Optional: CUDA-capable GPU for faster training

---

## Notes

### E-Learning App
- Fully functional prototype
- Uses Supabase for data persistence
- Responsive design (mobile-friendly)
- Clean, modern UI

### Healthcare RL System
- **Important**: Demonstration system only
- NOT for clinical use without validation
- Extensive ethical considerations included
- Comprehensive documentation provided
- Educational and research purposes

---

## Questions?

### E-Learning App
- Check `package.json` for scripts
- Review source code (well-commented)
- Inspect browser console for debugging

### Healthcare RL System
- Start with `healthcare-rl/QUICKSTART.md`
- Read `healthcare-rl/README.md` for details
- Review `healthcare-rl/ETHICS.md` for guidelines
- All code extensively commented

---

## Credits

Both projects demonstrate:
- Clean code practices
- Comprehensive documentation
- Ethical considerations
- Real-world applicability
- Educational value

The Healthcare RL project specifically supports **UN SDG 3: Good Health and Well-being** through intelligent resource allocation.

---

## License

These projects are for educational and demonstration purposes.

- **E-Learning App**: Open for learning and modification
- **Healthcare RL**: Research and education only; clinical deployment requires extensive validation and regulatory approval

---

## Quick Reference

| Task | Command |
|------|---------|
| **E-Learning App** |
| Install | `npm install` |
| Dev server | `npm run dev` |
| Build | `npm run build` |
| **Healthcare RL** |
| Install | `cd healthcare-rl && pip install -r requirements.txt` |
| Web interface | `cd healthcare-rl && streamlit run app.py` |
| Train model | `cd healthcare-rl && python train.py` |
| Generate data | `cd healthcare-rl && python data/dataset_generator.py` |
| Help | `cd healthcare-rl && python train.py --help` |

---

Happy coding! Choose the project that matches your interests and skill level.
